from __future__ import annotations

import argparse
import random
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Generator, List, Union

import numpy as np
import torch
import utils
from skimage.measure import label, regionprops
from skimage.transform import resize, rotate
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, Subset

# NOTE: Arguments in this source file are only for your convenience. They will not be used
# during evaluation but you can use them for easier experimentation with your solution.
DEFAULT_EPOCHS = 60
DEFAULT_SEED = 42

parser = argparse.ArgumentParser()
parser.add_argument("--example", default=3, type=int, help="Example argument.")
parser.add_argument(
    "--epochs", default=DEFAULT_EPOCHS, type=int, help="Number of training epochs."
)
parser.add_argument(
    "--seed", default=DEFAULT_SEED, type=int, help="Random seed for reproducibility."
)

SPACE_THRESHOLD = 40  # pixels
AREA_VALID_LETTER_THRESHOLD = 100  # pixels
INITIAL_LINE_PIXEL = 50  # pixels
CHARACTER_INNER_SIZE = 24  # fit ink inside a 28x28 input with a small margin


@dataclass
class BoundedCharacter:
    image: np.ndarray
    top: int
    left: int
    bottom: int
    right: int

    def __post_init__(self):
        self.height = self.bottom - self.top
        self.width = self.right - self.left
        self.area = self.height * self.width


class Book:
    def __init__(self, pages: List[Page], phrases: utils.Phrases) -> None:
        self.pages = pages
        self._phrases = phrases
        self.matched_phrases: List[List[str]] = [
            self._match_levenshtein_phrases(page.predicted_lines) for page in pages
        ]
        self.ordered_commands: List[str] = self._phrases_to_ordered_commands(
            self.matched_phrases, [page.page_number for page in pages]
        )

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

    def _match_levenshtein_phrases(
        self, classified_lines: List[List[str]]
    ) -> List[str]:
        return [
            min(
                self._phrases.phrases,
                key=lambda phrase: self._levenshtein_distance(
                    "".join(line).replace(" ", ""), phrase.replace(" ", "")
                ),
            )
            for line in classified_lines[:-1]  # here we ignore last line
        ]

    def _levenshtein_distance(self, s1: str, s2: str) -> int:
        if len(s1) < len(s2):
            return self._levenshtein_distance(s2, s1)

        if len(s2) == 0:
            return len(s1)

        previous_row = range(len(s2) + 1)
        for i, c1 in enumerate(s1):
            current_row = [i + 1]
            for j, c2 in enumerate(s2):
                insertions = previous_row[j + 1] + 1
                deletions = current_row[j] + 1
                substitutions = previous_row[j] + (c1 != c2)
                current_row.append(min(insertions, deletions, substitutions))
            previous_row = current_row

        return previous_row[-1]


class Page:
    def __init__(
        self,
        characters: List[BoundedCharacter],
        char_classifier_path: Path,
        dig_classifier_path: Path,
        device: torch.device,
    ) -> None:
        self.characters: List[BoundedCharacter] = self._remove_small_components(
            characters
        )
        self.lines: List[List[BoundedCharacter]] = [
            self._merge_overlapping_components(line) for line in self.chars_to_lines()
        ]
        self.characters = [char for line in self.lines for char in line]
        self.classifier = PageClassifier.from_checkpoints(
            char_classifier_path, dig_classifier_path, device
        )

        self._rescale_characters()
        self.page_number: int = self.classifier.classify_page(self)
        self.predicted_lines: List[List[str]] = (
            self.classifier.predict_characters_in_page(self)
        )

    def chars_to_lines(self) -> List[List[BoundedCharacter]]:
        lines: List[List[BoundedCharacter]] = []
        line_bottom = -1

        # Characters in the same row have overlapping vertical bounds.
        for char in sorted(self.characters, key=lambda c: c.top):
            if not lines or char.top > line_bottom:
                lines.append([])
                line_bottom = char.bottom
            lines[-1].append(char)
            line_bottom = max(line_bottom, char.bottom)

        for line in lines:
            line.sort(key=lambda c: c.left)

        return lines

    @staticmethod
    def _remove_small_components(
        characters: List[BoundedCharacter],
    ) -> List[BoundedCharacter]:
        return [char for char in characters if char.area >= AREA_VALID_LETTER_THRESHOLD]

    @staticmethod
    def _merge_overlapping_components(
        characters: List[BoundedCharacter],
    ) -> List[BoundedCharacter]:
        merged: List[BoundedCharacter] = []
        for char in characters:  # already sorted from left to right
            if (
                not merged
                or char.left >= merged[-1].right
                or char.top >= merged[-1].bottom
                or char.bottom <= merged[-1].top
            ):
                merged.append(char)
                continue

            previous = merged[-1]
            top = min(previous.top, char.top)
            left = previous.left
            bottom = max(previous.bottom, char.bottom)
            right = max(previous.right, char.right)
            image = np.zeros((bottom - top, right - left), dtype=previous.image.dtype)
            image[
                previous.top - top : previous.bottom - top,
                previous.left - left : previous.right - left,
            ] = previous.image
            patch = image[
                char.top - top : char.bottom - top,
                char.left - left : char.right - left,
            ]
            np.maximum(patch, char.image, out=patch)
            merged[-1] = BoundedCharacter(image, top, left, bottom, right)

        return merged

    def _rescale_characters(
        self, target_height: int = 28, target_width: int = 28
    ) -> None:
        # Preserve aspect ratio while fitting the ink inside the classifier input.
        inner_height = max(1, round(target_height * CHARACTER_INNER_SIZE / 28))
        inner_width = max(1, round(target_width * CHARACTER_INNER_SIZE / 28))

        for char in self.characters:
            height, width = char.image.shape
            scale = min(inner_height / height, inner_width / width)
            new_height = min(inner_height, max(1, round(height * scale)))
            new_width = min(inner_width, max(1, round(width * scale)))

            resized = resize(
                char.image,
                (new_height, new_width),
                anti_aliasing=True,
                preserve_range=True,
            ).astype(np.float32)
            padded = np.zeros((target_height, target_width), dtype=np.float32)
            top = (target_height - new_height) // 2
            left = (target_width - new_width) // 2
            padded[top : top + new_height, left : left + new_width] = resized
            char.image = padded


class PageClassifier:
    def __init__(self, char_model: SmallCNN, dig_model: SmallCNN, device: torch.device):
        self.char_model = char_model
        self.dig_model = dig_model
        self.device = device

    @classmethod
    def from_checkpoints(
        cls, char_classifier_path: Path, dig_classifier_path: Path, device: torch.device
    ) -> "PageClassifier":
        char_model = SmallCNN(num_classes=26).to(device)
        char_model.load_state_dict(
            torch.load(char_classifier_path, map_location=device)
        )
        char_model.eval()

        dig_model = SmallCNN(num_classes=10).to(device)
        dig_model.load_state_dict(torch.load(dig_classifier_path, map_location=device))
        dig_model.eval()

        return cls(char_model, dig_model, device)

    def classify_page(self, page: Page) -> int:
        # take last line and predict its digits
        last_line = page.lines[-1]
        page_n_str = ""
        for char in last_line:
            char_tensor = (
                torch.from_numpy(char.image).unsqueeze(0).unsqueeze(0).to(self.device)
            )
            predicted_digit = self.dig_model.predict(char_tensor)
            page_n_str += str(predicted_digit.item())
        return int(page_n_str)

    def predict_characters_in_page(self, page: Page) -> List[List[str]]:
        predicted_lines: List[List[str]] = []
        for line_index, line in enumerate(page.lines):
            predicted_line: List[str] = []
            for char_index, char in enumerate(line):
                if (
                    line_index < len(page.lines) - 1
                    and char_index > 0
                    and char.left - line[char_index - 1].right > SPACE_THRESHOLD
                ):
                    predicted_line.append(" ")
                char_tensor = (
                    torch.from_numpy(char.image)
                    .unsqueeze(0)
                    .unsqueeze(0)
                    .to(self.device)
                )
                is_number_line = line_index == len(page.lines) - 1
                model = self.dig_model if is_number_line else self.char_model
                predicted_char = model.predict(char_tensor)
                predicted_line.append(
                    str(predicted_char.item())
                    if is_number_line
                    else chr(predicted_char.item() + ord("A"))
                )
            predicted_lines.append(predicted_line)
        return predicted_lines


class SmallCNN(torch.nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.conv1 = torch.nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1)
        self.conv2 = torch.nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.fc1 = torch.nn.Linear(64 * 7 * 7, 128)
        self.fc2 = torch.nn.Linear(128, num_classes)

    def forward(self, x):
        x = torch.relu(self.conv1(x))
        x = torch.max_pool2d(x, 2)
        x = torch.relu(self.conv2(x))
        x = torch.max_pool2d(x, 2)
        x = x.view(x.size(0), -1)
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x

    def predict(self, x):
        self.eval()
        with torch.no_grad():
            output = self.forward(x)
            _, predicted = torch.max(output, 1)
        return predicted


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


class AugmentedEMNISTDataset(Dataset):
    def __init__(self, dataset: Subset, seed: int):
        self.dataset = dataset
        self.rng = random.Random(seed)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        image, label = self.dataset[index]
        if self.rng.random() >= 0.7:
            return image, label

        rotated = rotate(
            image[0].numpy(),
            angle=self.rng.uniform(-5, 5),
            resize=False,
            order=1,
            mode="constant",
            cval=0,
            preserve_range=True,
        ).astype(np.float32)
        dy, dx = self.rng.randint(-1, 1), self.rng.randint(-1, 1)
        height, width = rotated.shape
        shifted = np.zeros_like(rotated)
        shifted[
            max(dy, 0) : height + min(dy, 0),
            max(dx, 0) : width + min(dx, 0),
        ] = rotated[
            max(-dy, 0) : height - max(dy, 0),
            max(-dx, 0) : width - max(dx, 0),
        ]
        return torch.from_numpy(shifted[None, :, :]), label


class PageReader:
    def __init__(self, note: str) -> None:
        # TODO: Place any initialisation of your method in here.
        # Argument 'note' is passed to this method by the evaluator. It is a single string
        # argument that you can use for something, e.g., name of the trained/loaded model
        # in the fit method.
        self._phrases = utils.Phrases()
        self.seed = DEFAULT_SEED
        self.epochs = DEFAULT_EPOCHS
        self._base_path = Path(__file__).resolve().parent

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
            print("Training letter classifier.")
            self._train_emnist_classifier(
                Path("emnist_data/emnist_train_big.npz"),
                letters=True,
            )
            print("Training digit classifier.")
            self._train_emnist_classifier(
                Path("emnist_data/emnist_train_num.npz"),
                letters=False,
            )

        else:
            print("Loading the solution from saved files.")

    def solve(
        self, pages: np.ndarray
    ) -> Dict[SolveEnum, Union[List[List[str]], List[str]]]:
        # TODO: This method should solve a single page reading task.
        # It gets a stack of page images on its input. You have to process and classify
        # all pages and return the text you extracted from each page, phrases which you
        # matched on each page (both in the input order of the pages) and the final list
        # of movement commands in the correct order according to the page numbers.
        page_objects = list(self._pages_to_page_objects(pages))
        book = Book(page_objects, self._phrases)

        classified_text: List[List[str]] = [
            ["".join(line) for line in page.predicted_lines] for page in book.pages
        ]
        matched_phrases: List[List[str]] = book.matched_phrases
        ordered_commands: List[str] = book.ordered_commands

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

    def _pages_to_page_objects(self, pages: np.ndarray) -> Generator[Page, Any, Any]:
        for page in pages:
            characters = self._extract_characters_from_page(page)
            page_obj = Page(
                characters,
                self._base_path / "best_model_letters.pth",
                self._base_path / "best_model_digits.pth",
                torch.device("cuda" if torch.cuda.is_available() else "cpu"),
            )
            yield page_obj

    def _extract_characters_from_page(self, page: np.ndarray) -> List[BoundedCharacter]:
        labeled_page = label(page > 0, connectivity=2)
        regions = regionprops(labeled_page)
        characters: List[BoundedCharacter] = []
        for region in regions:
            top, left, bottom, right = region.bbox
            char_image = page[top:bottom, left:right]
            characters.append(BoundedCharacter(char_image, top, left, bottom, right))
        return characters

    def _train_emnist_classifier(self, filename: Path, letters: bool = True) -> None:
        # set pytorch seed
        torch.manual_seed(self.seed)

        base_path = self._base_path
        print(base_path)
        dataset_full = EMNISTDataset(base_path / filename, letters=letters)

        # stratified split
        train_indices, val_indices = train_test_split(
            np.arange(len(dataset_full)),
            test_size=0.2,
            stratify=dataset_full.labels.numpy(),
            random_state=self.seed,
        )

        train_dataset = AugmentedEMNISTDataset(
            Subset(dataset_full, train_indices), self.seed
        )
        val_dataset = Subset(dataset_full, val_indices)
        train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=128, shuffle=False)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        model = SmallCNN(num_classes=26 if letters else 10).to(device)
        loss_fn = torch.nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

        best_val_accuracy = 0.0

        # Training loop
        for epoch in range(self.epochs):
            model.train()
            for images, labels in train_loader:
                images, labels = images.to(device), labels.to(device)
                optimizer.zero_grad()
                outputs = model(images)
                loss = loss_fn(outputs, labels)
                loss.backward()
                optimizer.step()

            # Validation loop
            model.eval()
            val_loss = 0.0
            correct = 0
            total = 0
            with torch.no_grad():
                for images, labels in val_loader:
                    images, labels = images.to(device), labels.to(device)
                    outputs = model(images)
                    loss = loss_fn(outputs, labels)
                    val_loss += loss.item()
                    _, predicted = torch.max(outputs.data, 1)
                    total += labels.size(0)
                    correct += (predicted == labels).sum().item()

            # Calculate average validation loss and accuracy
            val_loss /= len(val_loader)
            accuracy = 100 * correct / total
            if accuracy > best_val_accuracy:
                best_val_accuracy = accuracy
                # save the best checkpoint
                model_path = (
                    base_path / f"best_model_{'letters' if letters else 'digits'}.pth"
                )
                print(f"Saving best model to {model_path}")
                torch.save(model.state_dict(), model_path)

            print(
                f"Epoch {epoch + 1}, Val Loss: {val_loss:.4f}, Accuracy: {accuracy:.2f}%"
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


if __name__ == "__main__":
    args = parser.parse_args([] if "__file__" not in globals() else None)
    main(args)
