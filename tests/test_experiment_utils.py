import tempfile
import unittest
from pathlib import Path

from optics.experiment_utils import get_output_directory


class GetOutputDirectoryTest(unittest.TestCase):
    def test_creates_directory_named_after_script(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            project_root = Path(temporary_directory)

            output_directory = get_output_directory(
                project_root,
                "/somewhere/example_script.py",
            )

            self.assertEqual(
                output_directory,
                project_root / "outputs" / "example_script",
            )
            self.assertTrue(output_directory.is_dir())


if __name__ == "__main__":
    unittest.main()
