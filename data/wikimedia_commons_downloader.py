"""Télécharge des images librement licenciées depuis Wikimedia Commons.

Utilise l'API publique officielle (pas de scraping HTML) : interroge une catégorie,
récupère l'URL, l'auteur et la licence de chaque fichier, puis télécharge les images
dans data/raw/<style>/ avec un metadata.json de traçabilité.

Exemple :
    python wikimedia_commons_downloader.py --category "Kente cloth" --style kente --limit 25
"""
import argparse
import json
import re
import time
from pathlib import Path
from urllib.parse import urlparse

import requests

API_URL = "https://commons.wikimedia.org/w/api.php"
# Wikimedia exige un User-Agent identifiable avec un contact (cf. politique User-Agent) :
# https://meta.wikimedia.org/wiki/User-Agent_policy — sinon les requêtes sont throttlées.
HEADERS = {
    "User-Agent": (
        "SD-African-Art-Project/1.0 "
        "(educational use, master IA course; contact: diengkya04@gmail.com)"
    )
}


def api_get(params: dict, timeout: int = 30, max_retries: int = 5) -> requests.Response:
    """GET avec retry/backoff sur 429, en respectant Retry-After si fourni."""
    for attempt in range(max_retries):
        r = requests.get(API_URL, params=params, headers=HEADERS, timeout=timeout)
        if r.status_code != 429:
            r.raise_for_status()
            return r
        wait = int(r.headers.get("Retry-After", 2 ** attempt))
        print(f"  429 Too Many Requests, nouvelle tentative dans {wait}s...")
        time.sleep(wait)
    r.raise_for_status()
    return r


def get_category_members(category: str, limit: int) -> list[str]:
    titles, cmcontinue = [], None
    while len(titles) < limit:
        params = {
            "action": "query",
            "list": "categorymembers",
            "cmtitle": f"Category:{category}",
            "cmtype": "file",
            "cmlimit": min(50, limit - len(titles)),
            "format": "json",
        }
        if cmcontinue:
            params["cmcontinue"] = cmcontinue
        r = api_get(params)
        data = r.json()
        titles += [m["title"] for m in data["query"]["categorymembers"]]
        cmcontinue = data.get("continue", {}).get("cmcontinue")
        if not cmcontinue:
            break
    return titles[:limit]


def get_file_info(title: str) -> dict | None:
    params = {
        "action": "query",
        "titles": title,
        "prop": "imageinfo",
        "iiprop": "url|extmetadata|size|mime",
        "format": "json",
    }
    r = api_get(params)
    pages = r.json()["query"]["pages"]
    page = next(iter(pages.values()))
    if "imageinfo" not in page:
        return None
    info = page["imageinfo"][0]
    if not info.get("mime", "").startswith("image/"):
        return None
    meta = info.get("extmetadata", {})
    return {
        "title": title,
        "url": info["url"],
        "width": info.get("width"),
        "height": info.get("height"),
        "author": re.sub("<[^<]+?>", "", meta.get("Artist", {}).get("value", "inconnu")),
        "license": meta.get("LicenseShortName", {}).get("value", "inconnu"),
    }


def download(url: str, dest: Path) -> None:
    r = requests.get(url, headers=HEADERS, timeout=60, stream=True)
    r.raise_for_status()
    with open(dest, "wb") as f:
        for chunk in r.iter_content(8192):
            f.write(chunk)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", required=True, help='Ex: "Kente cloth"')
    ap.add_argument("--style", required=True, help="Nom du style (dossier de sortie)")
    ap.add_argument("--limit", type=int, default=25)
    ap.add_argument("--min-size", type=int, default=512, help="Largeur/hauteur min. en px")
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()

    out_dir = Path(args.out_dir or f"data/raw/{args.style}")
    out_dir.mkdir(parents=True, exist_ok=True)

    titles = get_category_members(args.category, args.limit * 2)
    print(f"{len(titles)} fichiers trouvés dans la catégorie '{args.category}'")

    records = []
    n = 0
    for title in titles:
        if n >= args.limit:
            break
        info = get_file_info(title)
        time.sleep(0.3)
        if info is None:
            continue
        if (info["width"] or 0) < args.min_size or (info["height"] or 0) < args.min_size:
            continue
        ext = Path(urlparse(info["url"]).path).suffix.lstrip(".").lower()
        if ext not in ("jpg", "jpeg", "png", "webp"):
            continue
        fname = f"{n:04d}.{ext}"
        try:
            download(info["url"], out_dir / fname)
        except requests.RequestException as e:
            print(f"  échec téléchargement {title}: {e}")
            continue
        info["filename"] = fname
        records.append(info)
        n += 1
        print(f"  [{n}/{args.limit}] {fname}  ({info['license']}, {info['author']})")
        time.sleep(0.2)  # courtoisie envers l'API publique

    with open(out_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    print(f"\n{n} images téléchargées dans {out_dir}/ (metadata.json inclus)")


if __name__ == "__main__":
    main()
