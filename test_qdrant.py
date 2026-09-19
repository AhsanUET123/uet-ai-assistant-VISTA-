from app.database.qdrant_db import QdrantDatabase, COLLECTION_NAME


def main():
    db = QdrantDatabase()

    db.create_collection()

    collections = db.get_client().get_collections().collections

    print("Available collections:")

    for collection in collections:
        print(f"- {collection.name}")

    print()
    print(f"Target collection: {COLLECTION_NAME}")


if __name__ == "__main__":
    main()