
from sqlalchemy.dialects.postgresql import insert

from app.db.session import SessionLocal
from app.models import Camera


CAMERAS = [
    {
        "id": "camera-entry-01",
        "name": "Entry Camera",
        "location": "Main Gate",
        "direction": "entry",
        "is_active": True
    },
    {
        "id": "camera-exit-01",
        "name": "Exit Camera",
        "location": "Main Gate",
        "direction": "exit",
        "is_active": True
    }
]


def main():

    print("=" * 60)
    print("Vision - Database Seed")
    print("=" * 60)

    with SessionLocal.begin() as db:

        for camera in CAMERAS:

            statement = (
                insert(Camera)
                .values(**camera)
                .on_conflict_do_nothing(
                    index_elements=["id"]
                )
            )

            result = db.execute(statement)

            if result.rowcount == 1:

                print(
                    f"[CREATED] {camera['id']}"
                )

            else:

                print(
                    f"[EXISTS] {camera['id']}"
                )

    print("=" * 60)
    print("Database seed completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
