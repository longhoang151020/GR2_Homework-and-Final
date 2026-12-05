from http.cookiejar import CookieJar
from pathlib import Path
import shutil
import ssl
from urllib.request import HTTPCookieProcessor, HTTPSHandler, Request, build_opener

try:
    import gdown
except ImportError:
    gdown = None

try:
    import certifi
except ImportError:
    certifi = None

BASE_DIR = Path(__file__).resolve().parent

FILES = {
    "train": {
        "sentences": "https://drive.google.com/uc?id=1nzak5OkrheRV1ltOGCXkT671bmjODLhP&export=download",
        "sentiments": "https://drive.google.com/uc?id=1ye-gOZIBqXdKOoi_YxvpT6FeRNmViPPv&export=download",
        "topics": "https://drive.google.com/uc?id=14MuDtwMnNOcr4z_8KdpxprjbwaQ7lJ_C&export=download",
    },
    "validation": {
        "sentences": "https://drive.google.com/uc?id=1sMJSR3oRfPc3fe1gK-V3W5F24tov_517&export=download",
        "sentiments": "https://drive.google.com/uc?id=1GiY1AOp41dLXIIkgES4422AuDwmbUseL&export=download",
        "topics": "https://drive.google.com/uc?id=1DwLgDEaFWQe8mOd7EpF-xqMEbDLfdT-W&export=download",
    },
    "test": {
        "sentences": "https://drive.google.com/uc?id=1aNMOeZZbNwSRkjyCWAGtNCMa3YrshR-n&export=download",
        "sentiments": "https://drive.google.com/uc?id=1vkQS5gI0is4ACU58-AbWusnemw7KZNfO&export=download",
        "topics": "https://drive.google.com/uc?id=1_ArMpDguVsbUGl-xSMkTF_p5KpZrmpSB&export=download",
    },
}


def _build_ssl_context() -> ssl.SSLContext:
    """Create an SSL context using certifi or macOS system CA certs if needed."""
    if certifi is not None:
        return ssl.create_default_context(cafile=certifi.where())

    paths = ssl.get_default_verify_paths()
    if paths.cafile and Path(paths.cafile).exists():
        return ssl.create_default_context()

    mac_cafile = Path("/etc/ssl/cert.pem")
    if mac_cafile.exists():
        return ssl.create_default_context(cafile=str(mac_cafile))

    return ssl.create_default_context()


def download_file(url: str, output: Path) -> None:
    """Download a file using gdown if available, otherwise urllib."""
    if gdown is not None:
        gdown.download(url=url, output=str(output), quiet=False)
        return

    opener = build_opener(
        HTTPCookieProcessor(CookieJar()),
        HTTPSHandler(context=_build_ssl_context()),
    )
    req = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with opener.open(req, timeout=60) as resp:
        content_type = resp.headers.get("Content-Type", "")
        if "text/html" in content_type:
            raise RuntimeError(
                f"Google Drive returned HTML instead of file data for {url}. "
                "Install gdown (`pip3 install gdown`) and retry."
            )
        with output.open("wb") as f:
            shutil.copyfileobj(resp, f)


def main() -> None:
    for split, files in FILES.items():
        outputs_dir = BASE_DIR / split
        outputs_dir.mkdir(parents=True, exist_ok=True)

        for name, url in files.items():
            output = outputs_dir / f"{name}.txt"
            print(f"Downloading {split}/{name}.txt...")
            download_file(url, output)

    print("Download completed!!")


if __name__ == "__main__":
    main()
