import tempfile
import unittest
from pathlib import Path

from tools.aggregate_iwls2024 import DEFAULT_MAPPING, load_mapping
from tools.collect_aig_nodes import read_and_count


class MappingTests(unittest.TestCase):
    def test_mapping_covers_full_suite_once(self):
        categories, benchmark_to_family = load_mapping(DEFAULT_MAPPING)
        self.assertEqual(len(categories), 8)
        self.assertEqual(len(benchmark_to_family), 100)
        self.assertEqual(benchmark_to_family["ex59"], "Known random-looking")
        self.assertEqual(benchmark_to_family["ex06"], "AES S-box and inverse S-box")


class AigerHeaderTests(unittest.TestCase):
    def test_reads_ascii_aag_header(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ex00.aag"
            path.write_bytes(b"aag 7 2 0 1 5\n")
            self.assertEqual(read_and_count(path), 5)

    def test_reads_binary_aig_header(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ex00.aig"
            path.write_bytes(b"aig 7 2 0 1 5\n\x00\xff")
            self.assertEqual(read_and_count(path), 5)


if __name__ == "__main__":
    unittest.main()
