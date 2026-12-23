"""Retired legacy Demo initializer; this entry point never creates data."""


def main() -> None:
    raise SystemExit(
        "Demo initialization is retired. The application uses the primary data store only. "
        "Existing data/demo content is preserved."
    )


if __name__ == "__main__":
    main()
