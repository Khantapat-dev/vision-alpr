
import unittest

from app.db.session import engine


def main() -> int:

    try:

        suite = unittest.defaultTestLoader.discover(
            "tests"
        )

        runner = unittest.TextTestRunner(
            verbosity=2
        )

        result = runner.run(suite)

        return (
            0 if result.wasSuccessful()
            else 1
        )

    finally:

        engine.dispose()

        print(
            "\nDatabase engine disposed"
        )


if __name__ == "__main__":

    raise SystemExit(
        main()
    )
