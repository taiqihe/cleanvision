from typing import List

IMAGE_PROPERTY: str = "image_property"
DUPLICATE: str = "duplicate"

IMAGE_PROPERTY_ISSUE_TYPES_LIST: List[str] = [
    "dark",
    "light",
    "odd_aspect_ratio",
    "low_information",
    "blurry",
    "grayscale",
    "odd_size",
]
DUPLICATE_ISSUE_TYPES_LIST: List[str] = ["exact_duplicates", "near_duplicates"]
SETS: str = "sets"

# number of chunks per worker for multiprocessing imap_unordered
CHUNKS_PER_WORKER = 4
MAX_RESOLUTION_FOR_BLURRY_DETECTION = 64

IMAGE_FILE_EXTENSIONS: List[str] = [
    "*.jpg",
    "*.JPG",
    "*.jpeg",
    "*.JPEG",
    "*.gif",
    "*.GIF",
    "*.jp2",
    "*.JP2",
    "*.png",
    "*.PNG",
    "*.tiff",
    "*.TIFF",
    "*.webp",
    "*.WebP",
    "*.WEBP",
]  # filetypes supported by PIL

DEFAULT_ISSUE_TYPES = [
    "dark",
    "light",
    "odd_aspect_ratio",
    "low_information",
    "exact_duplicates",
    "near_duplicates",
    "blurry",
    "grayscale",
    "odd_size",
]
