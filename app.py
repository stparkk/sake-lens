import base64
import json
import os
import re
import sqlite3
import uuid
from datetime import datetime
from pathlib import Path

from anthropic import Anthropic
from dotenv import load_dotenv
from flask import Flask, Response, render_template, request, send_from_directory

load_dotenv()

app = Flask(__name__, static_folder="static", template_folder="templates")
client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

DATA_DIR = Path(os.getenv("DATA_DIR", str(Path(__file__).parent / "data")))
IMAGES_DIR = DATA_DIR / "images"
DB_PATH = DATA_DIR / "sake.db"
DATA_DIR.mkdir(exist_ok=True)
IMAGES_DIR.mkdir(exist_ok=True)

SAKE_EXPERT_PROMPT = """당신은 사케(일본 청주) 전문 소믈리에입니다.
일본어 라벨을 정확히 읽고, 사케의 종류·양조 방법·맛의 특징에 정통합니다.
항상 요청한 JSON 형식만 반환하고, 다른 텍스트는 절대 포함하지 마세요."""


# ── DB ──────────────────────────────────────────────────────────────────────

def get_db():
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS sake_records (
            id               INTEGER PRIMARY KEY AUTOINCREMENT,
            name_japanese    TEXT,
            name_romanized   TEXT,
            brewery          TEXT,
            brewery_japanese TEXT,
            type             TEXT,
            type_korean      TEXT,
            region           TEXT,
            rice_type        TEXT,
            alcohol          TEXT,
            polish_rate      TEXT,
            description      TEXT,
            flavor_tags      TEXT,
            rating           TEXT,
            review_summary   TEXT,
            price_krw        TEXT,
            price_jpy        TEXT,
            food_pairing     TEXT,
            occasions        TEXT,
            similar_sakes    TEXT,
            image_filename   TEXT,
            notes            TEXT,
            tasted_at        TEXT,
            sources          TEXT
        )
    """)
    # 기존 DB 마이그레이션: sources 컬럼 없으면 추가
    try:
        conn.execute("ALTER TABLE sake_records ADD COLUMN sources TEXT")
    except sqlite3.OperationalError:
        pass
    conn.commit()
    conn.close()


init_db()


# ── Helpers ──────────────────────────────────────────────────────────────────

def json_resp(data, status=200):
    return Response(
        json.dumps(data, ensure_ascii=False),
        status=status,
        mimetype="application/json; charset=utf-8",
    )


def row_to_dict(row):
    d = dict(row)
    for field in ("flavor_tags", "food_pairing", "occasions", "similar_sakes", "sources"):
        if d.get(field):
            try:
                d[field] = json.loads(d[field])
            except Exception:
                d[field] = []
        else:
            d[field] = []
    if d.get("image_filename"):
        d["image_url"] = f"/data/images/{d['image_filename']}"
    return d


def search_web(query, max_results=5):
    try:
        from duckduckgo_search import DDGS
        with DDGS() as ddgs:
            return list(ddgs.text(query, max_results=max_results))
    except Exception:
        return []


def extract_json(text):
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            return None
    return None


def save_image(raw_bytes):
    filename = f"{uuid.uuid4().hex}.jpg"
    path = IMAGES_DIR / filename
    try:
        from PIL import Image
        import io
        img = Image.open(io.BytesIO(raw_bytes))
        img.thumbnail((900, 900))
        if img.mode != "RGB":
            img = img.convert("RGB")
        img.save(path, "JPEG", quality=82)
    except Exception:
        path.write_bytes(raw_bytes)
    return filename


# ── Routes ───────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/static/<path:filename>")
def serve_static(filename):
    return send_from_directory("static", filename)


@app.route("/data/images/<filename>")
def serve_image(filename):
    return send_from_directory(str(IMAGES_DIR), filename)


@app.route("/api/analyze", methods=["POST"])
def analyze():
    if "image" not in request.files:
        return json_resp({"error": "이미지가 없습니다"}, 400)

    image_file = request.files["image"]
    raw = image_file.read()
    if not raw:
        return json_resp({"error": "빈 이미지입니다"}, 400)

    media_type = image_file.content_type
    if media_type not in ("image/jpeg", "image/png", "image/gif", "image/webp"):
        media_type = "image/jpeg"
    image_data = base64.standard_b64encode(raw).decode("utf-8")

    # 1단계: Claude Vision 라벨 인식
    try:
        vision_resp = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=1500,
            system=[{"type": "text", "text": SAKE_EXPERT_PROMPT,
                     "cache_control": {"type": "ephemeral"}}],
            messages=[{
                "role": "user",
                "content": [
                    {"type": "image", "source": {
                        "type": "base64", "media_type": media_type, "data": image_data}},
                    {"type": "text", "text": (
                        "이 사케 병 라벨을 분석해서 아래 JSON만 반환하세요:\n"
                        '{"name_japanese":"일본어 이름","name_romanized":"로마자 표기",'
                        '"brewery":"양조장","brewery_japanese":"양조장 일본어",'
                        '"type":"사케 종류 일본어","type_korean":"사케 종류 한국어",'
                        '"region":"생산 지역","rice_type":"쌀 종류",'
                        '"alcohol":"도수 숫자만","polish_rate":"정미율 숫자만",'
                        '"description":"2~3문장 한국어 설명",'
                        '"flavor_tags":["태그1","태그2","태그3"]}\n'
                        "찾을 수 없는 값은 null로 표시하세요."
                    )},
                ],
            }],
        )
    except Exception as e:
        return json_resp({"error": f"이미지 분석 오류: {e}"}, 500)

    sake_info = extract_json(vision_resp.content[0].text)
    if not sake_info:
        return json_resp(
            {"error": "사케를 인식하지 못했습니다. 라벨이 잘 보이게 다시 찍어주세요."}, 422)

    # 2단계: 웹 검색
    search_name = sake_info.get("name_romanized") or sake_info.get("name_japanese", "")
    brewery = sake_info.get("brewery", "")
    reviews, prices = [], []
    if search_name:
        reviews = search_web(f'"{search_name}" sake review', 5)
        prices = search_web(f'"{search_name}" sake price', 3)

    # URL이 있는 결과만 출처로 저장
    def make_source(item, kind):
        url = item.get("href") or item.get("url") or ""
        title = item.get("title", "")
        if not url or not title:
            return None
        try:
            from urllib.parse import urlparse
            domain = urlparse(url).netloc.replace("www.", "")
        except Exception:
            domain = url
        return {"title": title, "url": url, "domain": domain, "type": kind}

    sources = [s for s in
               [make_source(r, "review") for r in reviews[:5]] +
               [make_source(r, "price") for r in prices[:3]]
               if s]

    # 3단계: Claude 종합 요약
    combined = reviews[:4] + prices[:2]
    search_text = "\n".join(
        f"- {r.get('title','')}: {r.get('body','')}"
        for r in combined if r.get("title") or r.get("body")
    )[:3000] or "검색 결과 없음"

    synth_prompt = (
        f'사케 "{search_name}" ({brewery}) 정보를 아래 JSON으로만 반환하세요:\n'
        f"웹검색:\n{search_text}\n"
        '{"rating":"평점(없으면null)","review_summary":"리뷰요약 2~3문장 한국어",'
        '"price_krw":"한국가격대(모르면null)","price_jpy":"일본가격대(모르면null)",'
        '"food_pairing":["음식1","음식2","음식3"],'
        '"occasions":["상황1","상황2"],'
        '"similar_sakes":["사케1","사케2"]}'
    )

    try:
        synth_resp = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=1000,
            system=[{"type": "text", "text": SAKE_EXPERT_PROMPT,
                     "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": synth_prompt}],
        )
        synthesis = extract_json(synth_resp.content[0].text) or {
            "review_summary": synth_resp.content[0].text}
    except Exception:
        synthesis = {
            "review_summary": "추가 정보 없음", "rating": None,
            "price_krw": None, "price_jpy": None,
            "food_pairing": [], "occasions": [], "similar_sakes": [],
        }

    # 4단계: DB 저장
    image_filename = save_image(raw)
    tasted_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    conn = get_db()
    try:
        cursor = conn.execute(
            """INSERT INTO sake_records (
                name_japanese, name_romanized, brewery, brewery_japanese,
                type, type_korean, region, rice_type, alcohol, polish_rate,
                description, flavor_tags, rating, review_summary,
                price_krw, price_jpy, food_pairing, occasions, similar_sakes,
                image_filename, tasted_at, sources
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                sake_info.get("name_japanese"), sake_info.get("name_romanized"),
                sake_info.get("brewery"), sake_info.get("brewery_japanese"),
                sake_info.get("type"), sake_info.get("type_korean"),
                sake_info.get("region"), sake_info.get("rice_type"),
                sake_info.get("alcohol"), sake_info.get("polish_rate"),
                sake_info.get("description"),
                json.dumps(sake_info.get("flavor_tags") or [], ensure_ascii=False),
                synthesis.get("rating"), synthesis.get("review_summary"),
                synthesis.get("price_krw"), synthesis.get("price_jpy"),
                json.dumps(synthesis.get("food_pairing") or [], ensure_ascii=False),
                json.dumps(synthesis.get("occasions") or [], ensure_ascii=False),
                json.dumps(synthesis.get("similar_sakes") or [], ensure_ascii=False),
                image_filename, tasted_at,
                json.dumps(sources, ensure_ascii=False),
            )
        )
        record_id = cursor.lastrowid
        conn.commit()
    finally:
        conn.close()

    return json_resp({
        "id": record_id,
        "sake_info": sake_info,
        "synthesis": synthesis,
        "image_url": f"/data/images/{image_filename}",
        "tasted_at": tasted_at,
        "sources": sources,
    })


@app.route("/api/library")
def library():
    q = request.args.get("q", "").strip()
    conn = get_db()
    try:
        if q:
            rows = conn.execute(
                """SELECT * FROM sake_records
                   WHERE name_japanese LIKE ? OR name_romanized LIKE ?
                      OR brewery LIKE ? OR type_korean LIKE ? OR region LIKE ?
                   ORDER BY tasted_at DESC""",
                (f"%{q}%",) * 5,
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM sake_records ORDER BY tasted_at DESC"
            ).fetchall()
    finally:
        conn.close()
    return json_resp([row_to_dict(r) for r in rows])


@app.route("/api/calendar/<int:year>/<int:month>")
def calendar_data(year, month):
    ym = f"{year:04d}-{month:02d}"
    conn = get_db()
    try:
        rows = conn.execute(
            "SELECT * FROM sake_records WHERE tasted_at LIKE ? ORDER BY tasted_at",
            (f"{ym}%",),
        ).fetchall()
    finally:
        conn.close()

    by_day = {}
    for row in rows:
        rd = row_to_dict(row)
        day = rd["tasted_at"][:10]
        by_day.setdefault(day, []).append(rd)

    return json_resp({"year": year, "month": month, "by_day": by_day})


@app.route("/api/record/<int:record_id>", methods=["PATCH"])
def update_record(record_id):
    data = request.get_json() or {}
    conn = get_db()
    try:
        conn.execute(
            "UPDATE sake_records SET notes=? WHERE id=?",
            (data.get("notes", ""), record_id)
        )
        conn.commit()
    finally:
        conn.close()
    return json_resp({"ok": True})


@app.route("/api/record/<int:record_id>", methods=["DELETE"])
def delete_record(record_id):
    conn = get_db()
    try:
        row = conn.execute(
            "SELECT image_filename FROM sake_records WHERE id=?", (record_id,)
        ).fetchone()
        if row and row["image_filename"]:
            img = IMAGES_DIR / row["image_filename"]
            if img.exists():
                img.unlink()
        conn.execute("DELETE FROM sake_records WHERE id=?", (record_id,))
        conn.commit()
    finally:
        conn.close()
    return json_resp({"ok": True})


if __name__ == "__main__":
    port = int(os.getenv("PORT", 5001))
    app.run(debug=False, host="0.0.0.0", port=port)
