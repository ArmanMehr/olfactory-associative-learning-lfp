import os


def get_file_list(
    path: str = "./", prefix: str = "*", abs_path: bool = False
) -> list[str]:
    """
    Return a list of files in a directory whose names start with a given prefix.

    Parameters
    ----------
    path : str, optional
        Directory to search. Defaults to the current directory ("./").
    prefix : str, optional
        Filename prefix to filter by. Use "*" (default) to match all files.
    abs_path : bool, optional
        If True, return absolute file paths. Otherwise, return filenames only.
        Defaults to False.

    Returns
    -------
    list[str]
        A list of matching filenames or absolute file paths. Returns an empty
        list if no files match.

    Raises
    ------
    FileNotFoundError
        If `path` does not exist.
    NotADirectoryError
        If `path` is not a directory.
    TypeError
        If `path` is not a string.

    Examples
    --------
    >>> get_file_list("/path/to/directory", "file_")
    ['file_1.txt', 'file_2.txt']

    >>> get_file_list("/path/to/directory", abs_path=True)
    ['/path/to/directory/file_1.txt',
     '/path/to/directory/image.png']
    """
    if prefix == "*":
        prefix = ""

    return [
        os.path.abspath(os.path.join(path, f)) if abs_path else f
        for f in os.listdir(path)
        if os.path.isfile(os.path.join(path, f)) and f.startswith(prefix)
    ]


def get_dir_list(
    path: str = "./", prefix: str = "*", abs_path: bool = False
) -> list[str]:
    """
    Retrieve a list of directories in a specified path that start with a given prefix.

    Parameters:
    path: Directory path to search. Defaults to current directory.
    prefix: Directory name prefix to filter. Use '*' to match all directories.
    abs_path: If True, return absolute directory paths. Otherwise, return directory names only.
              Defaults to False.

    Returns:
    List of directory names or absolute paths matching the prefix criteria.

    Raises:
    FileNotFoundError: If the path does not exist or is not a directory.
    ValueError: If the provided path is not a string.

    Example:
    >>> get_dir_list('/path/to/directory', 'data_')
    ['data_2023', 'data_2024']
    >>> get_dir_list('/path/to/directory', abs_path=True)
    ['/path/to/directory/data_2023', '/path/to/directory/backup']
    """
    if not isinstance(path, str):
        raise ValueError("Path must be a string")

    if not os.path.exists(path) or not os.path.isdir(path):
        raise FileNotFoundError(f"Path '{path}' does not exist or is not a directory")

    if prefix == "*":
        prefix = ""

    return [
        os.path.abspath(os.path.join(path, d)) if abs_path else d
        for d in os.listdir(path)
        if os.path.isdir(os.path.join(path, d)) and d.startswith(prefix)
    ]
