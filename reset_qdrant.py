
from app.database.qdrant_db import QdrantDatabase, COLLECTION_NAME


def main():
    db = QdrantDatabase()
    client = db.get_client()

    print(f"Cleaning collection: {COLLECTION_NAME}")

    # Get all existing point IDs
    result = client.scroll(
        collection_name=COLLECTION_NAME,
        limit=1000,
        with_payload=False,
        with_vectors=False,
    )

    points = result[0]

    print(f"Found {len(points)} existing point(s)")

    if points:
        point_ids = [point.id for point in points]

        client.delete(
            collection_name=COLLECTION_NAME,
            points_selector=point_ids,
        )

        print(f"Deleted {len(point_ids)} point(s)")

    collection_info = client.get_collection(
        collection_name=COLLECTION_NAME
    )

    print(f"Points remaining: {collection_info.points_count}")
    print("Collection is ready for fresh indexing.")


if __name__ == "__main__":
    main()