#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
YouTube AIサムネイル自動生成・自動設定 完全版

処理:
1. YouTubeの動画一覧を取得
2. 公開日時が古い動画から順番に並べる
3. 元サムネイルを保存
4. GPT-5.6でタイトル＋元画像を分析し、デザイン設計書を作成
5. gpt-image-2でサムネイルを編集生成
6. 1980×1080・2MB未満のJPEGへ整形
7. OAuth認証でYouTubeへ自動設定
8. 状態ファイルとCSVへ記録し、中断後も再開\n9. 安全判定や失敗は件数に含めず、成功するまで次の動画へ進む

初回テストでは TEST_COUNT = 1 のまま実行してください。
"""

from __future__ import annotations

import base64
import csv
import io
import json
import os
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional, TypeVar

import requests
from dotenv import load_dotenv
from openai import OpenAI
from PIL import Image, ImageOps

from google.auth.transport.requests import Request as GoogleAuthRequest
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload


# =========================================================
# 環境変数
# =========================================================

load_dotenv()

YOUTUBE_API_KEY = os.getenv("YOUTUBE_API_KEY", "").strip()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
CHANNEL_ID = os.getenv("CHANNEL_ID", "").strip()

if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY がありません。.envを確認してください。")
if not YOUTUBE_API_KEY:
    raise RuntimeError("YOUTUBE_API_KEY がありません。.envを確認してください。")
if not CHANNEL_ID:
    raise RuntimeError("CHANNEL_ID がありません。.envを確認してください。")

client = OpenAI(api_key=OPENAI_API_KEY)


# =========================================================
# 実行設定
# =========================================================

MAX_VIDEOS: Optional[int] = None
# Noneなら全動画を取得してから古い順に並べる

# 古い動画から処理する
OLDEST_FIRST = True

# 古い順に並べた後、最初から何件飛ばすか
START_INDEX = 35

# 1回の実行で新しく処理する動画数
# 最初は必ず1本で確認してください。制限なしにする場合は None
TEST_COUNT: Optional[int] = 200

# True: 生成後、自動でYouTubeへ設定
# False: 画像生成・保存だけ行う
AUTO_UPLOAD_TO_YOUTUBE = True

# Trueにすると既存画像も作り直す
FORCE_REGENERATE = False

# Trueにすると、アップロード済みでも再度YouTubeへ設定する
FORCE_REUPLOAD = False

# 安全判定時は、非性的な舞台・衣装表現へ安全化して1回だけ再試行
RETRY_POLICY_BLOCKED_ONCE = True

# 安全化しても拒否された場合は次へ進む。
# 状態は skipped_policy_retry_failed となり、次回実行時には再挑戦される。
SKIP_POLICY_BLOCKED = True


# =========================================================
# AIモデル・画像設定
# =========================================================

DESIGN_MODEL = "gpt-5.6"
IMAGE_MODEL = "gpt-image-2"

# gpt-image-2は各辺が16の倍数である必要があるため、
# 1984×1088で生成し、最終的に1980×1080へ整形する
IMAGE_API_SIZE = "1984x1088"
IMAGE_QUALITY = "high"

FINAL_WIDTH = 1980
FINAL_HEIGHT = 1080

# YouTubeのカスタムサムネイル上限は2MB
YOUTUBE_MAX_BYTES = 2 * 1024 * 1024
JPEG_START_QUALITY = 92
JPEG_MIN_QUALITY = 50


# =========================================================
# ファイル・ディレクトリ
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

ORIGINAL_DIR = BASE_DIR / "original_thumbnails"
OUTPUT_DIR = BASE_DIR / "ai_thumbnails"
DESIGN_DIR = BASE_DIR / "thumbnail_designs"

STATE_FILE = BASE_DIR / "thumbnail_state.json"
LOG_CSV = BASE_DIR / "thumbnail_log.csv"
DESIGN_HISTORY_FILE = BASE_DIR / "design_history.json"

CLIENT_SECRET_FILE = BASE_DIR / "client_secret.json"
YOUTUBE_TOKEN_FILE = BASE_DIR / "youtube_token.json"

for directory in (ORIGINAL_DIR, OUTPUT_DIR, DESIGN_DIR):
    directory.mkdir(parents=True, exist_ok=True)


# =========================================================
# 再試行設定
# =========================================================

RETRY_COUNT = 3
RETRY_WAIT_SECONDS = 10
WAIT_BETWEEN_VIDEOS = 5

T = TypeVar("T")



def is_credit_exhausted_error(error_text: str) -> bool:
    text = error_text.lower()
    return (
        "credit_balance_exhausted" in text
        or "insufficient_quota" in text
        or "no credits remaining" in text
    )

def retry(
    func: Callable[..., T],
    *args: Any,
    retry_count: int = RETRY_COUNT,
    **kwargs: Any,
) -> T:
    last_error: Optional[Exception] = None

    for attempt in range(1, retry_count + 1):
        try:
            return func(*args, **kwargs)
        except Exception as exc:
            last_error = exc
            error_text = str(exc)

            if is_non_retryable_error(error_text):
                raise

            if attempt >= retry_count:
                break

            wait_seconds = RETRY_WAIT_SECONDS * attempt
            print(f"一時エラー: {attempt}/{retry_count}")
            print(error_text)
            print(f"{wait_seconds}秒後に再試行します。")
            time.sleep(wait_seconds)

    assert last_error is not None
    raise last_error


def is_policy_error(error_text: str) -> bool:
    text = error_text.lower()
    return any(
        word in text
        for word in (
            "moderation_blocked",
            "content_policy",
            "policy",
            "safety",
            "not allowed",
            "disallowed",
            "blocked",
            "violates",
            "unsafe",
        )
    )


def is_non_retryable_error(error_text: str) -> bool:
    text = error_text.lower()

    fixed_errors = (
        "invalid_api_key",
        "incorrect api key",
        "authentication",
        "invalid_grant",
        "insufficient_quota",
        "exceeded your current quota",
        "credit balance",
        "auto recharge",
        "forbidden",
        "quotaexceeded",
        "dailylimitexceeded",
        "video not found",
        "invalid video",
    )

    return is_policy_error(text) or any(word in text for word in fixed_errors)


# =========================================================
# JSON・状態管理
# =========================================================

def load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default

    try:
        with path.open("r", encoding="utf-8") as file:
            return json.load(file)
    except (json.JSONDecodeError, OSError):
        backup = path.with_suffix(path.suffix + ".broken")
        try:
            path.replace(backup)
            print(f"壊れたJSONを退避しました: {backup}")
        except OSError:
            pass
        return default


def save_json(path: Path, data: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")

    with temporary.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)

    temporary.replace(path)


def load_state() -> dict[str, Any]:
    state = load_json(STATE_FILE, {})
    return state if isinstance(state, dict) else {}


def update_state(
    state: dict[str, Any],
    video_id: str,
    **values: Any,
) -> None:
    current = state.setdefault(video_id, {})
    current.update(values)
    current["updated_at"] = datetime.now().isoformat(timespec="seconds")
    save_json(STATE_FILE, state)


def load_design_history() -> list[dict[str, Any]]:
    history = load_json(DESIGN_HISTORY_FILE, [])
    return history if isinstance(history, list) else []


def append_design_history(
    video_id: str,
    title: str,
    design: dict[str, Any],
) -> None:
    history = load_design_history()
    history.append(
        {
            "video_id": video_id,
            "title": title,
            "concept": design.get("concept", ""),
            "headline": design.get("headline", ""),
            "composition": design.get("composition", ""),
            "color_palette": design.get("color_palette", ""),
            "background": design.get("background", ""),
            "saved_at": datetime.now().isoformat(timespec="seconds"),
        }
    )

    # 重複回避には直近30件を保存
    save_json(DESIGN_HISTORY_FILE, history[-30:])


# =========================================================
# CSVログ
# =========================================================

LOG_FIELDS = [
    "timestamp",
    "video_id",
    "published_at",
    "title",
    "original_thumbnail_path",
    "design_path",
    "ai_thumbnail_path",
    "generation_status",
    "youtube_upload_status",
    "error",
]


def append_log(**values: Any) -> None:
    exists = LOG_CSV.exists()

    row = {field: values.get(field, "") for field in LOG_FIELDS}
    row["timestamp"] = datetime.now().isoformat(timespec="seconds")

    with LOG_CSV.open("a", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=LOG_FIELDS)

        if not exists:
            writer.writeheader()

        writer.writerow(row)


# =========================================================
# YouTube動画一覧取得
# =========================================================

def get_uploads_playlist_id() -> str:
    url = "https://www.googleapis.com/youtube/v3/channels"
    params = {
        "part": "contentDetails",
        "id": CHANNEL_ID,
        "key": YOUTUBE_API_KEY,
    }

    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()
    data = response.json()

    items = data.get("items", [])
    if not items:
        raise RuntimeError(
            "CHANNEL_IDに一致するチャンネルが見つかりません。"
            "YOUTUBE_API_KEYとCHANNEL_IDを確認してください。"
        )

    return items[0]["contentDetails"]["relatedPlaylists"]["uploads"]


def get_all_videos() -> list[dict[str, str]]:
    playlist_id = get_uploads_playlist_id()
    videos: list[dict[str, str]] = []
    next_page_token: Optional[str] = None

    while True:
        url = "https://www.googleapis.com/youtube/v3/playlistItems"
        params: dict[str, Any] = {
            "part": "snippet,contentDetails",
            "playlistId": playlist_id,
            "maxResults": 50,
            "key": YOUTUBE_API_KEY,
        }

        if next_page_token:
            params["pageToken"] = next_page_token

        response = requests.get(url, params=params, timeout=30)
        response.raise_for_status()
        data = response.json()

        for item in data.get("items", []):
            snippet = item.get("snippet", {})
            content = item.get("contentDetails", {})

            video_id = str(content.get("videoId", "")).strip()
            title = str(snippet.get("title", "")).strip()
            published_at = str(
                content.get("videoPublishedAt")
                or snippet.get("publishedAt", "")
            ).strip()

            # 削除・非公開化されたプレイリスト項目を除外
            if not video_id or not title or title in (
                "Deleted video",
                "Private video",
            ):
                continue

            thumbnails = snippet.get("thumbnails", {})
            thumb_url = ""

            for key in ("maxres", "standard", "high", "medium", "default"):
                if key in thumbnails and thumbnails[key].get("url"):
                    thumb_url = thumbnails[key]["url"]
                    break

            videos.append(
                {
                    "video_id": video_id,
                    "title": title,
                    "published_at": published_at,
                    "thumb_url": thumb_url,
                }
            )

            if MAX_VIDEOS is not None and len(videos) >= MAX_VIDEOS:
                break

        if MAX_VIDEOS is not None and len(videos) >= MAX_VIDEOS:
            break

        next_page_token = data.get("nextPageToken")
        if not next_page_token:
            break

    videos.sort(
        key=lambda item: item.get("published_at", ""),
        reverse=not OLDEST_FIRST,
    )

    return videos


def download_original_thumbnail(video_id: str, thumb_url: str) -> Path:
    path = ORIGINAL_DIR / f"{video_id}.jpg"

    if path.exists() and path.stat().st_size > 0:
        return path

    if not thumb_url:
        raise RuntimeError("元サムネイルURLがありません。")

    response = requests.get(thumb_url, timeout=30)
    response.raise_for_status()

    if not response.content:
        raise RuntimeError("元サムネイルの取得結果が空です。")

    path.write_bytes(response.content)
    return path


# =========================================================
# 画像入力
# =========================================================

def image_to_data_url(path: Path) -> str:
    suffix = path.suffix.lower()
    mime = "image/png" if suffix == ".png" else "image/jpeg"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def extract_json_object(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        value = json.loads(cleaned)
        if isinstance(value, dict):
            return value
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if match:
        value = json.loads(match.group(0))
        if isinstance(value, dict):
            return value

    raise ValueError("設計AIの応答からJSONを読み取れませんでした。")


# =========================================================
# AIデザイン設計
# =========================================================

def create_thumbnail_design(
    title: str,
    original_path: Path,
    video_id: str,
) -> dict[str, Any]:
    design_path = DESIGN_DIR / f"{video_id}.json"

    if design_path.exists() and not FORCE_REGENERATE:
        existing = load_json(design_path, {})
        if isinstance(existing, dict) and existing:
            return existing

    history = load_design_history()[-8:]
    history_text = json.dumps(history, ensure_ascii=False, indent=2)

    instruction = f"""
あなたは日本トップクラスのYouTubeサムネイルの
クリエイティブディレクターです。

動画タイトル:
{title}

添付画像は現在の動画サムネイルです。
人物・衣装・表情・ポーズ・舞台内容を観察し、この動画だけに最適化した
1980×1080のYouTubeサムネイル設計書を作成してください。

目的:
- スマートフォンの小さな表示でも一瞬で内容と感情が伝わる
- 元画像の人物を主役として活かす
- 顔や本人らしさをできるだけ保つ
- 安価なAI広告ではなく、プロの映画ポスター・音楽広告レベルにする
- 誇張しすぎて動画内容と無関係な釣り画像にはしない
- 文字は短く、通常2〜8文字程度の自然な日本語
- 人物の顔や重要部分と文字を重ねない
- 上下左右に安全余白を取る
- 同じ炎、赤黒、中央配置、左右分割などを機械的に反復しない
- タイトルと画像に応じて、毎回ゼロから発想する

直近の設計履歴:
{history_text}

直近履歴と、構図・配色・背景・文字の雰囲気が重ならないようにしてください。
履歴が空の場合は無視してください。

次のキーを持つJSONオブジェクトだけを返してください。
Markdownや説明文は付けないでください。

{{
  "title_analysis": "動画の見どころ",
  "target_viewer": "想定視聴者",
  "click_trigger": "クリックしたくなる心理",
  "emotion": "最優先の感情",
  "concept": "今回だけのデザインコンセプト",
  "headline": "画像内に入れる短い日本語。不要なら空文字",
  "subheadline": "必要な場合のみ。不要なら空文字",
  "composition": "人物サイズ、位置、視線誘導、余白",
  "subject_preservation": "元人物の顔・衣装・ポーズで保つ部分",
  "background": "背景の具体的な設計",
  "lighting": "照明と光の具体的な設計",
  "color_palette": "主色・補助色・アクセント色",
  "typography": "文字位置・大きさ・質感・縁取り",
  "effects": "必要な演出だけ",
  "avoid": "今回避ける表現",
  "image_prompt": "画像編集AIへ渡す、詳細で実行可能な日本語プロンプト"
}}
""".strip()

    response = client.responses.create(
        model=DESIGN_MODEL,
        input=[
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": instruction},
                    {
                        "type": "input_image",
                        "image_url": image_to_data_url(original_path),
                        "detail": "high",
                    },
                ],
            }
        ],
    )

    response_text = getattr(response, "output_text", "")
    if not response_text:
        raise RuntimeError("設計AIからテキスト応答が返りませんでした。")

    design = extract_json_object(response_text)
    design["video_id"] = video_id
    design["video_title"] = title
    design["created_at"] = datetime.now().isoformat(timespec="seconds")

    save_json(design_path, design)
    append_design_history(video_id, title, design)

    return design


def build_image_edit_prompt(
    title: str,
    design: dict[str, Any],
    safe_retry: bool = False,
) -> str:
    design_json = json.dumps(design, ensure_ascii=False, indent=2)

    safe_retry_instruction = ""
    if safe_retry:
        safe_retry_instruction = """
安全化した再試行条件:
- 添付画像の人物は成人の舞台出演者
- 人物は通常の舞台衣装を着用している
- 衣装を変更、透過、露出増加させない
- 身体的特徴を強調しない
- 官能的、挑発的、性的、フェティッシュな表現を避ける
- ポーズや表情を性的に誇張しない
- 健全な舞台公演、音楽ライブ、文化イベントとして表現する
- 背景、照明、舞台美術、色彩、タイポグラフィを中心に改善する
- 元人物を安全で自然な姿のまま維持する
"""

    return f"""
添付された元サムネイルを参考画像として、
YouTube用の完成サムネイルを1枚制作してください。

{safe_retry_instruction}

動画タイトル:
{title}

クリエイティブディレクターの設計書:
{design_json}

制作条件:
- 横長16:9のYouTubeサムネイル
- 元画像の主役人物をできるだけ同一人物として維持
- 顔立ち、髪型、衣装、表情、身体の自然さを高精度に保つ
- 人物を別人化しない
- 手指、目、歯、輪郭、衣装を破綻させない
- 設計書の構図・世界観・背景・照明・配色を忠実に実装
- スマートフォン表示でも人物と短い文字が明瞭
- 重要要素を端から十分に離す
- 文字は設計書のheadlineとsubheadlineだけを使う
- headlineが空なら文字を入れない
- 不要な英字、ロゴ、透かし、架空の文字を追加しない
- 元サムネイル内の不要な既存文字は整理・置換してよい
- 高級な商業広告、映画ポスター、音楽ライブ広告の完成度
- 過剰な炎、意味のない光線、安価なAI風エフェクトを避ける
- 最終成果物だけを生成する
""".strip()


# =========================================================
# 画像生成・整形
# =========================================================

def generate_ai_thumbnail(
    title: str,
    original_path: Path,
    video_id: str,
    design: dict[str, Any],
    safe_retry: bool = False,
) -> Path:
    output_path = OUTPUT_DIR / f"{video_id}.jpg"

    if (
        output_path.exists()
        and output_path.stat().st_size > 0
        and not FORCE_REGENERATE
        and not safe_retry
    ):
        return output_path

    prompt = build_image_edit_prompt(
        title,
        design,
        safe_retry=safe_retry,
    )

    with original_path.open("rb") as image_file:
        result = client.images.edit(
            model=IMAGE_MODEL,
            image=image_file,
            prompt=prompt,
            size=IMAGE_API_SIZE,
            quality=IMAGE_QUALITY,
            output_format="jpeg",
            output_compression=90,
        )

    if not result.data or not result.data[0].b64_json:
        raise RuntimeError("画像生成APIから画像データが返りませんでした。")

    raw_image = base64.b64decode(result.data[0].b64_json)
    save_youtube_ready_jpeg(raw_image, output_path)

    return output_path


def save_youtube_ready_jpeg(raw_image: bytes, output_path: Path) -> None:
    with Image.open(io.BytesIO(raw_image)) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB")

        # 画面を埋めるように中央基準でトリミング
        image = ImageOps.fit(
            image,
            (FINAL_WIDTH, FINAL_HEIGHT),
            method=Image.Resampling.LANCZOS,
            centering=(0.5, 0.5),
        )

        quality = JPEG_START_QUALITY
        best_data: Optional[bytes] = None

        while quality >= JPEG_MIN_QUALITY:
            buffer = io.BytesIO()
            image.save(
                buffer,
                format="JPEG",
                quality=quality,
                optimize=True,
                progressive=True,
                subsampling=0,
            )
            data = buffer.getvalue()

            if len(data) <= YOUTUBE_MAX_BYTES:
                best_data = data
                break

            quality -= 4

        if best_data is None:
            # 2MB以下にならない場合は色差サブサンプリングを許可
            quality = JPEG_MIN_QUALITY
            buffer = io.BytesIO()
            image.save(
                buffer,
                format="JPEG",
                quality=quality,
                optimize=True,
                progressive=True,
                subsampling=2,
            )
            best_data = buffer.getvalue()

        if len(best_data) > YOUTUBE_MAX_BYTES:
            raise RuntimeError(
                f"画像を2MB未満に圧縮できませんでした: "
                f"{len(best_data) / 1024 / 1024:.2f}MB"
            )

        output_path.write_bytes(best_data)


def validate_thumbnail(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"サムネイルがありません: {path}")

    file_size = path.stat().st_size

    if file_size <= 0:
        raise RuntimeError(f"サムネイルが空です: {path}")

    if file_size > YOUTUBE_MAX_BYTES:
        raise RuntimeError(
            f"サムネイルが2MBを超えています: "
            f"{file_size / 1024 / 1024:.2f}MB"
        )

    with Image.open(path) as image:
        if image.size != (FINAL_WIDTH, FINAL_HEIGHT):
            raise RuntimeError(
                f"画像サイズが不正です: {image.size} "
                f"（必要: {FINAL_WIDTH}×{FINAL_HEIGHT}）"
            )


# =========================================================
# YouTube OAuth・アップロード
# =========================================================

YOUTUBE_SCOPES = [
    "https://www.googleapis.com/auth/youtube.upload",
]


def get_authenticated_youtube() -> Any:
    if not CLIENT_SECRET_FILE.exists():
        raise FileNotFoundError(
            f"{CLIENT_SECRET_FILE.name} がありません。\n"
            f"Google Cloudでデスクトップアプリ用OAuthクライアントを作成し、\n"
            f"{CLIENT_SECRET_FILE} に配置してください。"
        )

    credentials: Optional[Credentials] = None

    if YOUTUBE_TOKEN_FILE.exists():
        try:
            credentials = Credentials.from_authorized_user_file(
                str(YOUTUBE_TOKEN_FILE),
                YOUTUBE_SCOPES,
            )
        except Exception:
            # トークン破損・スコープ変更時は再認証
            YOUTUBE_TOKEN_FILE.unlink(missing_ok=True)
            credentials = None

    if credentials and credentials.expired and credentials.refresh_token:
        credentials.refresh(GoogleAuthRequest())
        YOUTUBE_TOKEN_FILE.write_text(
            credentials.to_json(),
            encoding="utf-8",
        )

    if not credentials or not credentials.valid:
        flow = InstalledAppFlow.from_client_secrets_file(
            str(CLIENT_SECRET_FILE),
            YOUTUBE_SCOPES,
        )

        credentials = flow.run_local_server(
            host="localhost",
            port=0,
            authorization_prompt_message=(
                "ブラウザでYouTubeチャンネルを所有する"
                "Googleアカウントを選択してください: {url}"
            ),
            success_message=(
                "認証が完了しました。このブラウザ画面を閉じてください。"
            ),
            open_browser=True,
        )

        YOUTUBE_TOKEN_FILE.write_text(
            credentials.to_json(),
            encoding="utf-8",
        )

    return build(
        "youtube",
        "v3",
        credentials=credentials,
        cache_discovery=False,
    )


def upload_thumbnail_to_youtube(
    youtube: Any,
    video_id: str,
    image_path: Path,
) -> dict[str, Any]:
    validate_thumbnail(image_path)

    media = MediaFileUpload(
        str(image_path),
        mimetype="image/jpeg",
        resumable=False,
    )

    response = (
        youtube.thumbnails()
        .set(
            videoId=video_id,
            media_body=media,
        )
        .execute()
    )

    return response


# =========================================================
# 進行判定
# =========================================================

def is_generation_complete(
    video_id: str,
    state: dict[str, Any],
) -> bool:
    output_path = OUTPUT_DIR / f"{video_id}.jpg"

    return (
        output_path.exists()
        and output_path.stat().st_size > 0
        and state.get(video_id, {}).get("generation_status") == "success"
    )


def is_upload_complete(
    video_id: str,
    state: dict[str, Any],
) -> bool:
    return state.get(video_id, {}).get("youtube_upload_status") == "success"


def needs_processing(
    video_id: str,
    state: dict[str, Any],
) -> bool:
    generated = is_generation_complete(video_id, state)
    uploaded = is_upload_complete(video_id, state)

    if FORCE_REGENERATE:
        return True

    if not generated:
        return True

    if AUTO_UPLOAD_TO_YOUTUBE and (FORCE_REUPLOAD or not uploaded):
        return True

    return False


# =========================================================
# メイン処理
# =========================================================

def main() -> None:
    print("=" * 72)
    print("YouTube AIサムネイル自動生成・自動設定")
    print("=" * 72)
    print(f"順番: {'古い動画から' if OLDEST_FIRST else '新しい動画から'}")
    print(f"開始位置: {START_INDEX}")
    print(f"今回の処理上限: {TEST_COUNT if TEST_COUNT is not None else '制限なし'}")
    print(f"YouTube自動設定: {AUTO_UPLOAD_TO_YOUTUBE}")
    print(f"既存画像を再生成: {FORCE_REGENERATE}")
    print(f"アップロード済みを再設定: {FORCE_REUPLOAD}")
    print("=" * 72)

    state = load_state()

    youtube_uploader = None
    if AUTO_UPLOAD_TO_YOUTUBE:
        print("YouTube OAuth認証を確認中...")
        youtube_uploader = get_authenticated_youtube()
        print("YouTube OAuth認証完了")

    print("YouTubeから動画一覧を取得中...")
    videos = retry(get_all_videos)

    print(f"取得動画数: {len(videos)}")

    if videos:
        print("取得後の先頭5件（実際の処理順）:")
        for preview_index, preview in enumerate(videos[:5], start=1):
            print(
                f"  {preview_index}. {preview.get('published_at', '')} "
                f"| {preview.get('title', '')}"
            )

    if START_INDEX > 0:
        videos = videos[START_INDEX:]

    # success_count:
    #   画像生成と、AUTO_UPLOAD_TO_YOUTUBE=Trueの場合は
    #   YouTube設定まで正常完了した動画だけを数える。
    #   安全判定・生成失敗・アップロード失敗は件数に含めない。
    success_count = 0
    attempted_count = 0
    policy_skip_count = 0
    failed_count = 0

    for list_index, video in enumerate(
        videos,
        start=START_INDEX + 1,
    ):
        if TEST_COUNT is not None and success_count >= TEST_COUNT:
            break

        video_id = video["video_id"]
        title = video["title"]
        published_at = video["published_at"]
        thumb_url = video["thumb_url"]

        if not needs_processing(video_id, state):
            print(
                f"[{list_index}] 完了済み・スキップ: {title}"
            )
            continue

        attempted_count += 1

        print()
        print("-" * 72)
        print(
            f"[成功予定 {success_count + 1}"
            f"/{TEST_COUNT if TEST_COUNT is not None else '∞'}]"
        )
        print(f"[今回の試行 {attempted_count}]")
        print(f"[古い順 {list_index}/{START_INDEX + len(videos)}]")
        print(f"動画ID: {video_id}")
        print(f"公開日時: {published_at}")
        print(f"タイトル: {title}")
        print("-" * 72)

        original_path = ORIGINAL_DIR / f"{video_id}.jpg"
        design_path = DESIGN_DIR / f"{video_id}.json"
        output_path = OUTPUT_DIR / f"{video_id}.jpg"

        generation_status = state.get(video_id, {}).get(
            "generation_status",
            "",
        )
        upload_status = state.get(video_id, {}).get(
            "youtube_upload_status",
            "",
        )

        try:
            # -------------------------
            # 画像生成
            # -------------------------
            if FORCE_REGENERATE or not is_generation_complete(
                video_id,
                state,
            ):
                print("1/4 元サムネイルを取得中...")
                original_path = retry(
                    download_original_thumbnail,
                    video_id,
                    thumb_url,
                )

                print("2/4 AIがデザイン設計書を作成中...")
                design = retry(
                    create_thumbnail_design,
                    title,
                    original_path,
                    video_id,
                )

                print("3/4 AIサムネイルを生成中...")

                try:
                    output_path = retry(
                        generate_ai_thumbnail,
                        title,
                        original_path,
                        video_id,
                        design,
                    )
                except Exception as generation_error:
                    generation_error_text = str(generation_error)

                    if (
                        RETRY_POLICY_BLOCKED_ONCE
                        and is_policy_error(generation_error_text)
                    ):
                        print(
                            "安全判定を検出しました。"
                            "非性的な舞台・衣装表現へ安全化して1回だけ再試行します。"
                        )
                        output_path = generate_ai_thumbnail(
                            title,
                            original_path,
                            video_id,
                            design,
                            safe_retry=True,
                        )
                    else:
                        raise

                validate_thumbnail(output_path)

                generation_status = "success"
                update_state(
                    state,
                    video_id,
                    title=title,
                    published_at=published_at,
                    original_thumbnail_path=str(original_path),
                    design_path=str(design_path),
                    ai_thumbnail_path=str(output_path),
                    generation_status="success",
                    generation_error="",
                )

                size_mb = output_path.stat().st_size / 1024 / 1024
                print(
                    f"生成完了: {output_path} "
                    f"({FINAL_WIDTH}×{FINAL_HEIGHT}, {size_mb:.2f}MB)"
                )
            else:
                print("1〜3/4 画像生成済み。既存画像を使用します。")
                output_path = OUTPUT_DIR / f"{video_id}.jpg"
                validate_thumbnail(output_path)

            # -------------------------
            # YouTubeへ設定
            # -------------------------
            if AUTO_UPLOAD_TO_YOUTUBE:
                if FORCE_REUPLOAD or not is_upload_complete(
                    video_id,
                    state,
                ):
                    print("4/4 YouTubeへサムネイルを設定中...")

                    assert youtube_uploader is not None

                    retry(
                        upload_thumbnail_to_youtube,
                        youtube_uploader,
                        video_id,
                        output_path,
                    )

                    upload_status = "success"
                    update_state(
                        state,
                        video_id,
                        youtube_upload_status="success",
                        youtube_upload_error="",
                        youtube_uploaded_at=datetime.now().isoformat(
                            timespec="seconds"
                        ),
                    )

                    print("YouTubeサムネイル設定完了")
                else:
                    upload_status = "success"
                    print("4/4 YouTube設定済み。スキップします。")
            else:
                upload_status = "disabled"
                update_state(
                    state,
                    video_id,
                    youtube_upload_status="disabled",
                )
                print("4/4 YouTube自動設定はOFFです。")

            append_log(
                video_id=video_id,
                published_at=published_at,
                title=title,
                original_thumbnail_path=str(original_path),
                design_path=str(design_path),
                ai_thumbnail_path=str(output_path),
                generation_status=generation_status,
                youtube_upload_status=upload_status,
                error="",
            )

            # 正常完了した動画だけを1件として数える。
            # AUTO_UPLOAD_TO_YOUTUBE=Trueの場合は、
            # YouTubeへの設定成功後にだけここへ到達する。
            success_count += 1
            print(
                f"正常完了件数: "
                f"{success_count}/"
                f"{TEST_COUNT if TEST_COUNT is not None else '∞'}"
            )

        except Exception as exc:
            error_text = str(exc)
            policy_blocked = is_policy_error(error_text)

            if policy_blocked and SKIP_POLICY_BLOCKED:
                generation_status = "skipped_policy_retry_failed"
                policy_skip_count += 1
                print("安全化した再試行も安全判定で拒否されました。")
                print(
                    "この動画は成功件数に含めず次へ進みます。"
                    "次回の実行では再挑戦されます。"
                )
            else:
                generation_status = (
                    generation_status or "failed"
                )
                failed_count += 1
                print("処理失敗:")
                print(error_text)

                if is_credit_exhausted_error(error_text):
                    print("=" * 72)
                    print("OpenAI APIの残高不足を検知しました。")
                    print("これ以上処理を続けても全動画が429になるため、安全に終了します。")
                    print("残高を追加後、再度 python main.py を実行すると続きから再開します。")
                    print("=" * 72)
                    raise SystemExit(0)

                print("この動画は成功件数に含めず、次の動画へ進みます。")

            update_state(
                state,
                video_id,
                title=title,
                published_at=published_at,
                generation_status=generation_status,
                youtube_upload_status=upload_status or "failed",
                error=error_text,
            )

            append_log(
                video_id=video_id,
                published_at=published_at,
                title=title,
                original_thumbnail_path=str(original_path),
                design_path=str(design_path),
                ai_thumbnail_path=str(output_path),
                generation_status=generation_status,
                youtube_upload_status=upload_status or "failed",
                error=error_text,
            )

        if (
            TEST_COUNT is None
            or success_count < TEST_COUNT
        ):
            time.sleep(WAIT_BETWEEN_VIDEOS)

    print()
    print("=" * 72)
    print(f"今回の試行件数: {attempted_count}")
    print(f"正常完了件数: {success_count}")
    print(f"安全判定スキップ件数: {policy_skip_count}")
    print(f"その他の失敗件数: {failed_count}")

    if TEST_COUNT is not None and success_count < TEST_COUNT:
        print(
            f"対象動画を最後まで確認しましたが、"
            f"正常完了は {success_count}/{TEST_COUNT} 件でした。"
        )

    print("処理完了")
    print("=" * 72)


if __name__ == "__main__":
    main()
