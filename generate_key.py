"""
generate_key.py  -  apni API key banao aur .env me likh do.

    python generate_key.py
"""
import re
import secrets
from pathlib import Path

env = Path(__file__).resolve().parent / ".env"
key = "hp_" + secrets.token_urlsafe(32)

text = env.read_text(encoding="utf-8") if env.exists() else ""
if re.search(r"^API_KEY=.*$", text, flags=re.M):
    text = re.sub(r"^API_KEY=.*$", f"API_KEY={key}", text, flags=re.M)
else:
    text += f"\nAPI_KEY={key}\n"
env.write_text(text, encoding="utf-8")
print("New API key saved in .env:\n", key)
