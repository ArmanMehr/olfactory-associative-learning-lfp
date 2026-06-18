import os


def get_file_list(path: str = "./", prefix: str = "*") -> list[str]:
    """
    Retrieve a list of files in a specified directory that start with a given prefix.

    Parameters:
    path (str): The directory path from which to list the files. This should be a valid path
                to an existing directory.
    prefix (str, optional): The prefix that the files should start with. Default is '*',
                            which matches all files. If a different prefix is provided,
                            only files starting with that prefix will be included in the
                            returned list.

    Returns:
    list: A list of filenames (as strings) that are located in the specified directory
          and start with the given prefix. If no files match the criteria, an empty list
          is returned.

    Raises:
    FileNotFoundError: If the specified path does not exist or is not a directory.
    ValueError: If the provided path is not a string.

    Example:
    >>> getFileList('/path/to/directory', 'file_')
    ['file_1.txt', 'file_2.txt']

    >>> getFileList('/path/to/directory')
    ['file_1.txt', 'file_2.txt', 'image.png', 'document.pdf']
    """

    # Normalize the prefix to match all files if it's '*'
    if prefix == "*":
        prefix = ""

    # List all files in the directory that start with the specified prefix
    files = [
        f
        for f in os.listdir(path)
        if os.path.isfile(os.path.join(path, f)) and f.startswith(prefix)
    ]

    return files


def get_dir_list(path: str = "./", prefix: str = "*") -> list[str]:
    """
    Retrieve a list of directories in a specified path that start with a given prefix.

    Parameters:
    path: Directory path to search. Defaults to current directory.
    prefix: Directory name prefix to filter. Use '*' to match all directories.

    Returns:
    List of directory names matching the prefix criteria.

    Raises:
    FileNotFoundError: If the path does not exist or is not a directory.
    ValueError: If the provided path is not a string.

    Example:
    >>> get_dir_list('/path/to/directory', 'data_')
    ['data_2023', 'data_2024']
    >>> get_dir_list('/path/to/directory')
    ['data_2023', 'backup', 'logs']
    """
    if not isinstance(path, str):
        raise ValueError("Path must be a string")

    if not os.path.exists(path) or not os.path.isdir(path):
        raise FileNotFoundError(f"Path '{path}' does not exist or is not a directory")

    if prefix == "*":
        prefix = ""

    dirs = [
        d
        for d in os.listdir(path)
        if os.path.isdir(os.path.join(path, d)) and d.startswith(prefix)
    ]

    return dirs
