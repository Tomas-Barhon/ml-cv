import argparse
from enum import Enum
from pathlib import Path
from typing import Dict, List, Union

import numpy as np
import torch
import utils
from torch.utils.data import DataLoader, Dataset

# NOTE: Arguments in this source file are only for your convenience. They will not be used
# during evaluation but you can use them for easier experimentation with your solution.
parser = argparse.ArgumentParser()
parser.add_argument("--example", default=None, type=int, help="Example argument.")


class SolveEnum(Enum):
    CLASSIFIED_TEXT = 1
    MATCHED_PHRASES = 2
    ORDERED_COMMANDS = 3


class EMNISTDataset(Dataset):
    def __init__(self, path: Path, *, letters: bool):
        with np.load(path) as data:
            images = data["imgs"].astype(np.float32)
            labels = data["labels"].astype(np.int64)

        # The supplied letter labels are 10–35 (A–Z) so we convert
        if letters:
            labels -= 10

        # add channel dimension
        self.images = torch.from_numpy(images[:, None, :, :])
        self.labels = torch.from_numpy(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.images[index], self.labels[index]


class PageReader:
    def __init__(self, note: str) -> None:
        # TODO: Place any initialisation of your method in here.
        # Argument 'note' is passed to this method by the evaluator. It is a single string
        # argument that you can use for something, e.g., name of the trained/loaded model
        # in the fit method.
        self._phrases = utils.Phrases()

    def fit(self, training: bool) -> None:
        # TODO: Place your training, model saving and model loading code in here.
        # This method will be called once before any evaluation takes place so you should
        # set up all objects required for the task solving.
        # For example, running evaluation of a complete set of tasks will be done by
        # creating an instance of this class, calling this 'fit' method and then calling
        # 'solve' for every task.
        # >>> pr = PageReader()
        # >>> pr.fit(args.training)
        # >>> pr.solve(task1)
        # >>> pr.solve(task2) etc.
        #
        # This method should be able to train your solution on demand. That means, if
        # the argument 'training' is 'True' then you should train your classification
        # models and use the newly trained ones. If the argument is 'False' then you
        # should load models from saved files.
        if training:
            print("Training the solution on demand.")
        else:
            print("Loading the solution from saved files.")

    def solve(self, pages: np.ndarray) -> Dict[str, Union[List[List[str]], List[str]]]:
        # TODO: This method should solve a single page reading task.
        # It gets a stack of page images on its input. You have to process and classify
        # all pages and return the text you extracted from each page, phrases which you
        # matched on each page (both in the input order of the pages) and the final list
        # of movement commands in the correct order according to the page numbers.
        classified_text: List[List[str]] = None
        matched_phrases: List[List[str]] = None
        page_numbers: List[int] = None
        ordered_commands: List[str] = self._phrases_to_ordered_commands(
            matched_phrases, page_numbers
        )

        return {
            # The direct result of character classification including the page numbers.
            # One string for each line.
            SolveEnum.CLASSIFIED_TEXT: classified_text,
            # The result of matching classified lines of text onto phrases (no numbers).
            # One string per line.
            SolveEnum.MATCHED_PHRASES: matched_phrases,
            # The final concatenated result of phrases translated into commands ordered
            # according to the page numbers.
            SolveEnum.ORDERED_COMMANDS: ordered_commands,
        }

    def _phrases_to_ordered_commands(
        self, phrases: List[List[str]], page_numbers: List[int]
    ) -> List[str]:
        ordered_pages = sorted(zip(page_numbers, phrases), key=lambda x: x[0])
        ordered_commands = []
        for _, page_phrases in ordered_pages:
            for phrase in page_phrases:
                command = self._phrases.to_command(phrase)
                ordered_commands.append(command)
        return ordered_commands

    def _train_emnist_classifier(
        self, train_data_path: str, test_data_path: str, letters: bool = True
    ) -> None:
        base_path = Path(__file__).parent
        dataset_full = EMNISTDataset(base_path / train_data_path, letters=letters)
        return NotImplementedError(
            "Training of the EMNIST classifier is not implemented yet."
        )


def main(args: argparse.Namespace) -> None:
    # NOTE: You can run any test or visualisation that you want here or anywhere else.
    # However, you must not change the signature of 'PageReader.__init__', 'PageReader.fit'
    # or 'PageReader.solve'.
    #
    # Your solution will be evaluated using 'evaluator.py' as it was given to you. This
    # means that you should not change anything in 'evaluator.py'. Also, you should make
    # sure that your solution can be evaluated with on-demand training.
    #
    # Evaluation of your solution through the commandline can look like this:
    # >>> python .\evaluator.py --type=single --set=python_train --name=005 --verbose=2 --note=something
    # >>> python .\evaluator.py --type=full --set=python_train --verbose=1 --training
    # >>> python .\evaluator.py --type=full --set=python_validation --verbose=1

    # You can load maze run files using the following code:
    mr_path = "page_data/python_train/001.npz"
    maze_run = utils.MazeRunLoader.from_file(mr_path)
    print(f"Loaded maze run from '{mr_path}' with {len(maze_run.pages)} pages.")


if __name__ == "__main__":
    args = parser.parse_args([] if "__file__" not in globals() else None)
    main(args)
