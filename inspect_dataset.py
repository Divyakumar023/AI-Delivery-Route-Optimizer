import ijson
import os

DATA_DIR = (
    "amazon_last_mile_data/"
    "almrrc2021-data-training/model_build_inputs"
)

FILES = [
    "route_data.json",
    "package_data.json",
    "actual_sequences.json",
    "travel_times.json"
]

def show_structure(data, indent=0):
    prefix = " " * indent

    if isinstance(data, dict):
        for key, value in list(data.items())[:8]:
            print(f"{prefix}{key}: ", end="")
            if isinstance(value, dict):
                print("{")
                show_structure(value, indent + 2)
                print(f"{prefix}}}")
            elif isinstance(value, list):
                print(f"List with {len(value)} items")
            else:
                print(repr(value)[:150])

    elif isinstance(data, list):
        print(f"List with {len(data)} items")

for filename in FILES:
    path = os.path.join(DATA_DIR, filename)
    print("\n" + "=" * 55)
    print("FILE:", filename)

    try:
        with open(path, "rb") as f:
            records = ijson.kvitems(f, "")
            route_id, record = next(records)

            print("First record ID:", route_id)
            print("First record structure:")
            show_structure(record)

    except StopIteration:
        print("File is empty.")

    except Exception as e:
        print("Inspection error:", e)
