import os
from collections import defaultdict

def read_data(filename: str) -> list[int]:
    with open(filename, "r") as _data:
        return list(map(int, _data.read().splitlines()))

def discret_row(data: list[int]) -> dict[int, int]:
    hashmap = defaultdict(int)
    for i in data:
        hashmap[i] += 1
    return dict(hashmap)

def main():
    data = read_data("data.txt")
    data.sort()
    print(discret_row(data))



if __name__ == "__main__":
    main()