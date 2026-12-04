import json
import re
import requests
from langchain_core.tools import tool


@tool
def get_package_info(package_name: str) -> dict:
    """Look up a PyPI package's version and Python requirements.

    Use a distribution name such as requests or beautifulsoup4.
    Import names can differ from distribution names.
    This tool does not inspect installed packages or install anything.
    """
    package_name = package_name.strip()

    if (
        not package_name
        or len(package_name) > 100
        or not re.fullmatch(
            r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?",
            package_name,
        )
    ):
        return {"error": "Please provide a valid PyPI package name."}

    url = f"https://pypi.org/pypi/{package_name}/json"

    try:
        response = requests.get(url, timeout=15)

        if response.status_code == 404:
            return {
                "error": f"Package '{package_name}' was not found on PyPI."
            }

        response.raise_for_status()
        data = response.json()

    except requests.Timeout:
        return {"error": "The PyPI request timed out. Try again later."}

    except requests.RequestException:
        return {"error": "Could not retrieve package information from PyPI."}

    except ValueError:
        return {"error": "PyPI returned an invalid JSON response."}

    info = data.get("info") if isinstance(data, dict) else None

    if not isinstance(info, dict):
        return {"error": "The response did not contain package information."}

    return {
        "name": info.get("name") or package_name,
        "version": info.get("version"),
        "summary": (info.get("summary") or "")[:500],
        "requires_python": info.get("requires_python") or "Not specified",
        "source": url,
    }


# Run a lookup when this file is executed directly.
if __name__ == "__main__":
    result = get_package_info.invoke(
        {"package_name": "requests"}
    )
    print(json.dumps(result, indent=2))