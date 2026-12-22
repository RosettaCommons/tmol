import requests


def fetch_cif(pdbid: str) -> str:
    """Download a CIF structure from the RCSB PDB, raising on HTTP errors."""
    response = requests.get(
        f"https://files.rcsb.org/download/{pdbid.upper()}.cif", timeout=30
    )
    response.raise_for_status()
    return response.text
