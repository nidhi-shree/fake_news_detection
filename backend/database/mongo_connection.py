# database/mongo_connection.py
from pymongo import MongoClient
from config import MONGO_URI, MONGO_DB
import os

client = None

def get_db():
    global client
    if not MONGO_URI:
        print("[Mongo] No MONGO_URI provided. Database disabled.")
        return None

    if client is None:
        try:
            # Allow toggling insecure TLS for machines with TLS issues
            tls_insecure = os.getenv("MONGO_TLS_INSECURE", "False").lower() in ("true", "1", "yes")
            if tls_insecure:
                # Insecure: accepts invalid certs (use only for dev)
                client = MongoClient(MONGO_URI, tls=True, tlsAllowInvalidCertificates=True)
            else:
                client = MongoClient(MONGO_URI)

            # Try to access the DB once to verify connection
            client.admin.command('ping')
            print("[Mongo] Connected to MongoDB.")
        except Exception as e:
            print(f"[Mongo] Failed to connect: {e}")
            client = None
            return None

    try:
        return client[MONGO_DB]
    except Exception as e:
        print(f"[Mongo] Failed to access database '{MONGO_DB}': {e}")
        return None
