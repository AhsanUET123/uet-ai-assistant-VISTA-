
from app.database.qdrant_db import QdrantDatabase, COLLECTION_NAME


def main():
    db = QdrantDatabase()

    client = db.get_client()

    # Get collection information
    collection_info = client.get_collection(
        collection_name=COLLECTION_NAME
    )

    print("Collection:", COLLECTION_NAME)
    print("Points:", collection_info.points_count)

    print()
    print("Stored documents:")

    # Retrieve stored points
    result = client.scroll(
        collection_name=COLLECTION_NAME,
        limit=10,
        with_payload=True,
        with_vectors=False,
    )

    points = result[0]

    for point in points:
        print("-" * 50)
        print("ID:", point.id)
        print("Source:", point.payload.get("source"))
        print("Page:", point.payload.get("page_number"))
        print("Text:")
        print(point.payload.get("text"))


if __name__ == "__main__":
    main()

