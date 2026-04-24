import os
import sys
import time

import requests


HOST = os.environ.get("host", "http://localhost")
PORT = os.environ.get("port", "3000")
BASE_URL = f"{HOST}:{PORT}/api"

LOGIN = {"username": "a@b.com", "password": "metabot1"}
SETUP_USER = {
    "first_name": "a",
    "last_name": "b",
    "email": LOGIN["username"],
    "password": LOGIN["password"],
}

DB_PASSWORD = "metasample123"
APP_DB_PASSWORD = "mysecretpassword"
SSH_PRIVATE_KEY = """-----BEGIN OPENSSH PRIVATE KEY-----
b3BlbnNzaC1rZXktdjEAAAAACmFlczI1Ni1jdHIAAAAGYmNyeXB0AAAAGAAAABCUUjov89
a69l0fjxRMPj45AAAAEAAAAAEAAAAzAAAAC3NzaC1lZDI1NTE5AAAAINaVvzSukjVtGgdg
7ejckHZ8PbbMif9lqk7Ws+1excxJAAAAoCQiHwFoeVomvkBtGlh+hQWleLNXTc3spMmzHA
iE4Pt00S3XIw2bhjISY/sasSNnSTPULujlBY3UbnCbR7BzHilmf43Q7/Bc575GutTJ0cnc
7t6EAPhSl7lX7kXgLiHIf8RGrQuGlrTrfiGLhpojPEssV3GfBIzKiCd0VMxQmoEll2oIjJ
+8JBM0XOdRtK80gb1oezAdOI1h4mjRfYUp95c=
-----END OPENSSH PRIVATE KEY-----"""


def endpoint(path):
    return f"{BASE_URL}/{path}"


def postgres_database(name, host, dbname, user, password, port=None, ssh=False):
    details = {
        "host": host,
        "port": port,
        "dbname": dbname,
        "user": user,
        "password": password,
        "schema-filters-type": "all",
        "ssl": False,
        "tunnel-enabled": ssh,
        "advanced-options": False,
    }

    if ssh:
        details.update(
            {
                "tunnel-host": "ssh",
                "tunnel-port": 2222,
                "tunnel-user": "metabase",
                "tunnel-auth-option": "ssh-key",
                "tunnel-private-key": SSH_PRIVATE_KEY,
                "tunnel-private-key-passphrase": APP_DB_PASSWORD,
            }
        )

    return {
        "engine": "postgres",
        "name": name,
        "details": details,
        "is_full_sync": True,
        "is_on_demand": False,
        "is_sample": False,
        "cache_ttl": None,
        "refingerprint": False,
        "auto_run_queries": True,
        "schedules": {},
    }


DATABASES = [
    postgres_database("postgres-data1", "postgres-data1", "sample", "metabase", DB_PASSWORD),
    postgres_database("app-db", "app-db", "metabase", "metabase", APP_DB_PASSWORD, "5432"),
    postgres_database(
        "postgres-other",
        "postgres-another-data",
        "sample",
        "metabase",
        DB_PASSWORD,
        "5432",
    ),
    postgres_database("pg-ssh", "postgres-data1", "sample", "metabase", DB_PASSWORD, 5432, ssh=True),
    postgres_database(
        "postgres-other-ssh",
        "postgres-another-data",
        "sample",
        "metabase",
        DB_PASSWORD,
        5432,
        ssh=True,
    ),
    postgres_database("app-db-ssh", "app-db", "metabase", "metabase", APP_DB_PASSWORD, 5432, ssh=True),
]


def wait_for_health(session, attempts=60, delay_seconds=2):
    for _ in range(attempts):
        try:
            response = session.get(endpoint("health"), verify=False, timeout=10)
            if response.json().get("status") == "ok":
                return
        except (requests.RequestException, ValueError):
            pass

        time.sleep(delay_seconds)

    raise RuntimeError("Metabase did not become healthy")


def setup_metabase(session):
    token = session.get(endpoint("session/properties"), verify=False, timeout=10).json()["setup-token"]
    response = session.post(
        endpoint("setup"),
        verify=False,
        timeout=30,
        json={
            "token": token,
            "user": SETUP_USER,
            "prefs": {
                "site_name": "metabot1",
                "site_locale": "en",
                "allow_tracking": False,
            },
        },
    )
    response.raise_for_status()
    print(response.json())


def log_in(session):
    response = session.post(endpoint("session"), verify=False, timeout=30, json=LOGIN)
    response.raise_for_status()


def database_count():
    requested = int(os.environ.get("dbs", "1"))
    return max(0, min(requested, len(DATABASES)))


def add_databases(session):
    for database in DATABASES[:database_count()]:
        add_database(session, database)


def add_database(session, database):
    last_error = None

    for _ in range(2):
        try:
            session.post(endpoint("database"), verify=False, timeout=30, json=database)
            return
        except requests.RequestException as error:
            last_error = error

    if last_error is not None:
        raise last_error

    raise RuntimeError("Could not add database")


def main():
    session = requests.Session()
    wait_for_health(session)

    if os.environ.get("retry") == "yes":
        log_in(session)
    else:
        setup_metabase(session)

    add_databases(session)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(error, file=sys.stderr)
        sys.exit(1)
