import datetime
import os
from pathlib import Path


class OutputDirectoryFactory:
    def create(self, output_path: Path) -> None:
        os.makedirs(output_path, exist_ok=True)

    @staticmethod
    def extend_path_with_current_time(output_path):
        current_time = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        output_path = output_path / current_time
        return output_path
