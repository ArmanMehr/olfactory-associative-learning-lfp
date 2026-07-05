import re


def find_num_after_str(string: str, mystring: str):
    """
    Find the number that immediately follows a specified substring in a given string.

    This function searches for a specified substring (`mystring`) within a larger string (`string`)
    and returns the first number that appears immediately after that substring.
    The search is case-insensitive and ignores spaces.

    Parameters:
    - string (str): The input string in which to search for the substring and the following number.
    - mystring (str): The substring after which the function will look for a number.

    Returns:
    - int: The first number found immediately after the specified substring.
         If no number is found, the function will raise an IndexError.

    Example:
    >>> result = find_num_after_str("The price is apple 100 and banana 200", "apple")
    >>> print(result)
    100
    """
    string = string.replace(" ", "").lower()
    mystring = mystring.replace(" ", "").lower()
    digits = re.findall(rf"{mystring}(\d*)", string)
    digits = list(filter(None, digits))[-1]
    return int(digits)


def extract_numbers(input_str: str):
    """Extract all digit sequences from a string and return them as a list of strings."""
    return re.findall(r"\d+", input_str)


def contains_numbers(input_str: str) -> bool:
    """Check if the input string contains any numeric characters."""
    return any(char.isdigit() for char in input_str)
