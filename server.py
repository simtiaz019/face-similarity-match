import base64
import hashlib
import json
import os
from http.server import HTTPServer, SimpleHTTPRequestHandler
from urllib.parse import urlparse
from urllib import request, error
import io
from PIL import Image  # type: ignore

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PUBLIC_DIR = os.path.join(BASE_DIR, "public")
CONFIG_PATH = os.path.join(BASE_DIR, "config.json")
PORT = int(os.environ.get("PORT", "3000"))
MAX_BODY = 10 * 1024 * 1024  # 10MB
CONFIG = {}


class FaceMatchHandler(SimpleHTTPRequestHandler):
    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path == "/api/match":
            return self.handle_match()
        return self.send_error(404, "Not found")

    def do_GET(self):
        # Serve static files from PUBLIC_DIR, defaulting to index.html
        if self.path == "/":
            self.path = "/index.html"
        return SimpleHTTPRequestHandler.do_GET(self)

    def handle_match(self):
        content_length = int(self.headers.get("Content-Length", "0"))
        if content_length > MAX_BODY:
            return self.send_error(413, "Payload too large")

        body = self.rfile.read(content_length).decode("utf-8") if content_length else ""
        try:
            payload = json.loads(body or "{}")
            base64_image = payload.get("base64Image")
            uploaded_image = payload.get("uploadedImage")
            if not base64_image or not uploaded_image:
                return self.respond_json(400, {"error": "Both images are required."})

            normalized_base = strip_data_prefix(base64_image)
            normalized_upload = strip_data_prefix(uploaded_image)
            validate_base64(normalized_base)
            validate_base64(normalized_upload)

            results = run_providers(normalized_base, normalized_upload)
            return self.respond_json(200, {"results": results})
        except Exception as exc:
            return self.respond_json(400, {"error": str(exc) or "Invalid request"})

    def respond_json(self, status_code, payload):
        data = json.dumps(payload).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def translate_path(self, path):
        # Limit file serving to PUBLIC_DIR
        path = urlparse(path).path
        if path.startswith("/"):
            path = path[1:]
        safe_path = os.path.normpath(os.path.join(PUBLIC_DIR, path))
        if not safe_path.startswith(PUBLIC_DIR):
            return PUBLIC_DIR  # 403 later
        return safe_path


def run_providers(base, upload):
    providers = [
        ("ChatGPT", call_openai),
        ("Luxand", call_luxand),
        ("Face Recognition", call_face_recognition_local),
        ("DeepFace", call_deepface_local),
        ("InsightFace", call_insightface_local),
    ]

    results = []
    for name, handler in providers:
        try:
            res = handler(base, upload)
            items = res if isinstance(res, list) else [res]
            for item in items:
                results.append(
                    {
                        "provider": item.get("provider") or name,
                        "match": item["match"],
                        "source": item.get("source"),
                        "note": item.get("note"),
                    }
                )
        except Exception as exc:  # pylint: disable=broad-except
            results.append({"provider": name, "error": str(exc)})
    return results


def load_config():
    global CONFIG
    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as config_file:
            CONFIG = json.load(config_file) or {}
    except FileNotFoundError:
        CONFIG = {}
    except Exception as exc:  # pylint: disable=broad-except
        print(f"Failed to load config.json: {exc}")
        CONFIG = {}


def config_value(config_key, env_key=None):
    value = CONFIG.get(config_key)
    if value:
        return value
    if env_key:
        return os.environ.get(env_key)
    return None


def call_openai(base, upload):
    key = config_value("openai_api_key", "OPENAI_API_KEY")
    if not key:
        return {
            "match": pseudo_score("chatgpt", base, upload),
            "source": "mock",
            "note": "Set OPENAI_API_KEY to enable real calls.",
        }

    prompt = """You are comparing two photos, it may be same person, different person or event different gender, where the base image may be 5-10 years older than the recent upload, possibly with beard, glasses, or hair loss. Focus on core facial structure, not superficial changes, also if the person and gender is different then % should be near 0, only matched person and gender should have similsrity value. Respond ONLY with JSON: {"match": 82, "comment": "One-line rationale", "base_gender": "male/female/unknown", "recent_gender": "male/female/unknown"}. Return match 0-100."""

    body = {
        "model": config_value("openai_model", "OPENAI_MODEL") or "gpt-4o-mini",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base}"}},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{upload}"}},
                ],
            }
        ],
        "temperature": 0.2,
    }
    resp = post_json(
        "https://api.openai.com/v1/chat/completions",
        body,
        headers={"Authorization": f"Bearer {key}"},
    )
    content = resp.get("choices", [{}])[0].get("message", {}).get("content")
    match, comment, base_gender, recent_gender = parse_match_comment_gender(content)
    note_parts = []
    if comment:
        note_parts.append(comment)
    gender_bits = []
    if base_gender:
        gender_bits.append(f"base gender: {base_gender}")
    if recent_gender:
        gender_bits.append(f"recent gender: {recent_gender}")
    if gender_bits:
        note_parts.append("; ".join(gender_bits))
    note = " | ".join(note_parts) if note_parts else "Parsed from OpenAI response."
    return {"match": match, "source": "live", "note": note}


def call_luxand(base, upload):
    token = config_value("luxand_api_token", "LUXAND_API_TOKEN")
    if not token:
        return {
            "provider": "Luxand",
            "match": pseudo_score("luxand", base, upload),
            "source": "mock",
            "note": "Set LUXAND_API_TOKEN to enable Luxand calls.",
        }

    try:
        import requests  # type: ignore
    except Exception as exc:  # pylint: disable=broad-except
        return {"provider": "Luxand", "error": f"requests library not available: {exc}"}

    import tempfile
    f1 = f2 = None
    try:
        # Decode both images to temp files (Luxand similarity expects file uploads)
        f1 = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
        f1.write(base64.b64decode(strip_data_prefix(base), validate=True))
        f1.flush()

        f2 = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
        f2.write(base64.b64decode(strip_data_prefix(upload), validate=True))
        f2.flush()

        with open(f1.name, "rb") as fh1, open(f2.name, "rb") as fh2:
            files = {
                "face1": ("face1.jpg", fh1, "image/jpeg"),
                "face2": ("face2.jpg", fh2, "image/jpeg"),
            }
            resp = requests.post(
                "https://api.luxand.cloud/photo/similarity",
                headers={"token": token},
                files=files,
                timeout=60,
            )

        if resp.status_code != 200:
            return {"provider": "Luxand", "error": f"{resp.status_code}: {resp.text}"}
        data = resp.json()
        similarity = data.get("score")
        if similarity is None:
            return {"provider": "Luxand", "error": "No similarity value returned."}
        if similarity <= 1:
            similarity *= 100
        score = clamp(similarity)
        return {"provider": "Luxand", "match": score, "source": "live"}
    except Exception as exc:  # pylint: disable=broad-except
        return {"provider": "Luxand", "error": str(exc)}
    finally:
        if f1:
            try:
                os.remove(f1.name)
            except Exception:
                pass
        if f2:
            try:
                os.remove(f2.name)
            except Exception:
                pass


def call_gemini(base, upload):
    key = config_value("gemini_api_key", "GEMINI_API_KEY")
    if not key:
        return {
            "match": pseudo_score("gemini", base, upload),
            "source": "mock",
            "note": "Set GEMINI_API_KEY to enable real calls.",
        }

    prompt = (
        'Compare these two faces and reply with JSON {"match": number_between_0_and_100}. '
        "Do not include any other text."
    )
    body = {
        "contents": [
            {
                "parts": [
                    {"text": prompt},
                    {"inline_data": {"data": base, "mime_type": "image/jpeg"}},
                    {"inline_data": {"data": upload, "mime_type": "image/jpeg"}},
                ]
            }
        ],
        "generationConfig": {"temperature": 0.2},
    }
    model = config_value("gemini_model", "GEMINI_MODEL") or "gemini-1.5-flash-latest"
    resp = post_json(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}",
        body,
    )
    parts = resp.get("candidates", [{}])[0].get("content", {}).get("parts", [])
    text = " ".join([p.get("text", "") for p in parts])
    match = parse_match_from_text(text)
    return {"match": match, "source": "live"}


def call_zai(base, upload):
    key = config_value("zai_api_key", "ZAI_API_KEY")
    if not key:
        return {
            "match": pseudo_score("z.ai", base, upload),
            "source": "mock",
            "note": "Set ZAI_API_KEY to enable real calls.",
        }

    prompt = 'Return only JSON {"match": number} for the similarity of these faces (0-100).'
    body = {
        "model": config_value("zai_model", "ZAI_MODEL") or "glm-4v-plus",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base}"}},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{upload}"}},
                ],
            }
        ],
    }
    resp = post_json(
        "https://open.bigmodel.cn/api/paas/v4/chat/completions",
        body,
        headers={"Authorization": f"Bearer {key}"},
    )
    match = parse_match_from_text(resp.get("choices", [{}])[0].get("message", {}).get("content"))
    return {"match": match, "source": "live"}


def call_deepseek(base, upload):
    key = config_value("deepseek_api_key", "DEEPSEEK_API_KEY")
    if not key:
        return {
            "match": pseudo_score("deepseek", base, upload),
            "source": "mock",
            "note": "Set DEEPSEEK_API_KEY to enable real calls.",
        }

    prompt = 'Compare the two faces and respond only with JSON {"match": number_between_0_and_100}.'
    body = {
        "model": config_value("deepseek_model", "DEEPSEEK_MODEL") or "deepseek-chat",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base}"}},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{upload}"}},
                ],
            }
        ],
    }
    resp = post_json(
        "https://api.deepseek.com/v1/chat/completions",
        body,
        headers={"Authorization": f"Bearer {key}"},
    )
    match = parse_match_from_text(resp.get("choices", [{}])[0].get("message", {}).get("content"))
    return {"match": match, "source": "live"}


def call_onemin_ai(base, upload):
    key = config_value("onemin_api_key", "ONEMIN_API_KEY")
    if not key:
        return {
            "match": pseudo_score("onemin", base, upload),
            "source": "mock",
            "note": "Set ONEMIN_API_KEY to enable 1min.ai calls.",
        }

    models_raw = config_value("onemin_models", "ONEMIN_MODELS") or "gpt-4o,claude-3.5-sonnet,gemini-1.5-pro"
    model_list = [m.strip() for m in models_raw.split(",") if m.strip()]
    if not model_list:
        model_list = ["gpt-4o", "claude-3.5-sonnet", "gemini-1.5-pro"]

    prompt = (
        "You are comparing two photos of the same person, where the base image may be 5-10 years older "
        "than the recent upload, possibly with beard, glasses, or hair loss. Focus on core facial structure "
        "not superficial changes. Respond ONLY with JSON like "
        '{"match": 82, "comment": "One-line rationale about similarity and visible changes."}. '
        "Return match 0-100."
    )

    endpoint = config_value("onemin_endpoint", "ONEMIN_ENDPOINT") or "https://api.1min.ai/api/conversations"

    results = []

    for model in model_list:
        body = {
            "type": "CHAT",
            "title": "Face Match",
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base}"}},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{upload}"}},
                    ],
                }
            ],
        }

        try:
            resp = post_json(
                endpoint,
                body,
                headers={"API-KEY": key, "Content-Type": "application/json"},
            )

            match_value = (
                resp.get("match")
                or resp.get("similarity")
                or (resp.get("data") or {}).get("match")
                or (resp.get("data") or {}).get("similarity")
            )
            comment_value = (
                resp.get("comment")
                or (resp.get("data") or {}).get("comment")
            )

            if isinstance(match_value, (int, float)):
                results.append({
                    "provider": f"1min AI ({model})",
                    "match": clamp(match_value),
                    "source": "live",
                    "note": comment_value or "Match from 1min.ai conversation API.",
                })
                continue

            content_text = (
                resp.get("response")
                or (resp.get("data") or {}).get("response")
                or (resp.get("choices", [{}])[0].get("message", {}) or {}).get("content")
                or json.dumps(resp)
            )

            parsed_match, parsed_comment = parse_match_and_comment(content_text)
            results.append({
                "provider": f"1min AI ({model})",
                "match": parsed_match,
                "source": "live",
                "note": parsed_comment or "Parsed from AI response.",
            })
        except Exception as exc:  # pylint: disable=broad-except
            print(f"1min.ai face match error via conversation API ({model}): {exc}")
            results.append({"provider": f"1min AI ({model})", "error": str(exc)})

    return results


def call_face_recognition_local(base, upload):
    try:
        import face_recognition  # type: ignore
        import numpy as np  # type: ignore
    except Exception as exc:  # pylint: disable=broad-except
        return {"provider": "Face Recognition", "error": f"face_recognition not available: {exc}"}

    try:
        img1 = load_image_array(base, face_recognition, np)
        img2 = load_image_array(upload, face_recognition, np)
        enc1 = face_recognition.face_encodings(img1)
        enc2 = face_recognition.face_encodings(img2)
        if not enc1 or not enc2:
            return {"provider": "Face Recognition", "error": "No face detected in one or both images."}
        dist = face_recognition.face_distance([enc1[0]], enc2[0])[0]
        score = clamp(100 - (dist / 0.6) * 100)  # 0.6 typical threshold
        note = f"Face distance {dist:.3f} (score tuned to 0.6 threshold)"
        return {"provider": "Face Recognition", "match": score, "source": "local", "note": note}
    except Exception as exc:  # pylint: disable=broad-except
        return {"provider": "Face Recognition", "error": str(exc)}


def call_deepface_local(base, upload):
    try:
        from deepface import DeepFace  # type: ignore
    except Exception as exc:  # pylint: disable=broad-except
        return {"provider": "DeepFace", "error": f"DeepFace not available: {exc}"}

    import tempfile
    try:
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f1, tempfile.NamedTemporaryFile(
            suffix=".jpg", delete=False
        ) as f2:
            f1.write(base64.b64decode(base, validate=True))
            f1.flush()
            f2.write(base64.b64decode(upload, validate=True))
            f2.flush()
            result = DeepFace.verify(f1.name, f2.name, enforce_detection=False)
            gender_info = DeepFace.analyze(f1.name, actions=["gender"], enforce_detection=False)
    finally:
        try:
            os.remove(f1.name)
            os.remove(f2.name)
        except Exception:
            pass

    try:
        distance = result.get("distance")
        if distance is None:
            return {"provider": "DeepFace", "error": "No distance in DeepFace result."}
        score = clamp(100 - float(distance) * 120)  # tuned mapping
        gender = None
        if isinstance(gender_info, list) and gender_info:
            gender = gender_info[0].get("dominant_gender")
        elif isinstance(gender_info, dict):
            gender = gender_info.get("dominant_gender")
        note = f"Distance {distance}"
        if gender:
            note += f"; base gender: {gender}"
        return {"provider": "DeepFace", "match": score, "source": "local", "note": note}
    except Exception as exc:  # pylint: disable=broad-except
        return {"provider": "DeepFace", "error": str(exc)}


def call_insightface_local(base, upload):
    try:
        import cv2  # type: ignore
        import numpy as np  # type: ignore
        from insightface.app import FaceAnalysis  # type: ignore
    except Exception as exc:  # pylint: disable=broad-except
        return {"provider": "InsightFace", "error": f"InsightFace not available: {exc}"}

    try:
        app = FaceAnalysis(name="buffalo_l")
        app.prepare(ctx_id=-1, det_size=(640, 640))

        def embed(b64_str):
            data = base64.b64decode(b64_str, validate=True)
            img_array = np.frombuffer(data, dtype=np.uint8)
            img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError("Failed to decode image")
            faces = app.get(img)
            if not faces:
                raise ValueError("No face detected")
            face = faces[0]
            gender_val = getattr(face, "sex", None)
            if gender_val is None:
                gender_val = getattr(face, "gender", None)
            gender_label = None
            if gender_val is not None:
                gender_label = "male" if gender_val in (1, "male") else "female" if gender_val in (0, "female") else str(gender_val)
            return face.normed_embedding, gender_label

        (e1, gender1) = embed(base)
        (e2, gender2) = embed(upload)
        similarity = float(np.dot(e1, e2))  # cosine similarity
        score = clamp(((similarity + 1) / 2) * 100)  # map -1..1 to 0..100
        gender_bits = []
        if gender1:
            gender_bits.append(f"base gender: {gender1}")
        if gender2:
            gender_bits.append(f"testing gender: {gender2}")
        note = f"Cosine similarity {similarity:.3f}"
        if gender_bits:
            note = f"{note} | {'; '.join(gender_bits)}"
        return {
            "provider": "InsightFace",
            "match": score,
            "source": "local",
            "note": note,
        }
    except Exception as exc:  # pylint: disable=broad-except
        return {"provider": "InsightFace", "error": str(exc)}


def load_image_array(b64_str, face_recognition, np):
    data = base64.b64decode(b64_str, validate=True)
    return face_recognition.load_image_file(io.BytesIO(data))


def preprocess_faces(base_b64, upload_b64):
    return base_b64, upload_b64


def parse_match_comment_gender(text):
    if not text:
        raise ValueError("Empty AI response")
    try:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1:
            parsed = json.loads(text[start : end + 1])
            if isinstance(parsed.get("match"), (int, float)):
                return (
                    clamp(parsed["match"]),
                    parsed.get("comment"),
                    parsed.get("base_gender"),
                    parsed.get("recent_gender"),
                )
    except Exception:
        pass

    import re

    match_num = re.search(r"(\d+(?:\.\d+)?)", text)
    comment = text.strip()[:140] if text else None
    if match_num:
        return clamp(float(match_num.group(1))), comment, None, None
    raise ValueError("Could not parse match percentage")


def parse_match_from_text(text):
    match, _, _, _ = parse_match_comment_gender(text)
    return match


def clamp(value):
    return max(0, min(100, round(float(value))))


def pseudo_score(label, base, upload):
    digest = hashlib.sha1(f"{label}{base}{upload}".encode("utf-8")).hexdigest()
    return int(digest[:6], 16) % 101


def validate_base64(text):
    try:
        base64.b64decode(text, validate=True)
    except Exception as exc:  # pylint: disable=broad-except
        raise ValueError("Invalid base64 input") from exc


def strip_data_prefix(text):
    if text.startswith("data:") and "," in text:
        return text.split(",", 1)[1].strip()
    return text.strip()


def post_json(url, payload, headers=None):
    headers = headers or {}
    body = json.dumps(payload).encode("utf-8")
    req = request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    try:
        with request.urlopen(req, timeout=60) as resp:  # nosec B310
            charset = resp.headers.get_content_charset() or "utf-8"
            return json.loads(resp.read().decode(charset))
    except error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="ignore") if hasattr(exc, "read") else ""
        raise RuntimeError(f"HTTP error {exc.code}: {detail}") from exc
    except error.URLError as exc:
        raise RuntimeError(f"Network error: {exc.reason}") from exc


def run_server():
    load_config()
    os.chdir(PUBLIC_DIR)
    server = HTTPServer(("", PORT), FaceMatchHandler)
    print(f"Face match demo running at http://localhost:{PORT}")
    server.serve_forever()


if __name__ == "__main__":
    run_server()
