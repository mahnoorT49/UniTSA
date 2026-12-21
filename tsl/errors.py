class TSLError(Exception):
    """Any problem in a .tsl file. Always says which line."""
    def __init__(self, message: str, line: int = None):
        """Construct a TSL error prefixed with its source line when provided.

        Requires: message is a str; line is None or an int source line number.
        Effects: stores self.line and initializes Exception message.
        Returns: None.
        Raises: nothing."""
        self.line = line
        super().__init__(f'line {line}: {message}' if line else message)


class TSLErrors(TSLError):
    """Several problems found in one run. `errors` holds the TSLError objects, sorted by line.
    Being a TSLError, it is caught by every existing `except TSLError`."""
    def __init__(self, errors):
        """Group multiple TSLError objects sorted by source line number.

        Requires: errors is a non-empty iterable of TSLError instances.
        Effects: stores sorted list in self.errors and joins their messages with newlines.
        Returns: None.
        Raises: nothing."""
        self.errors = sorted(errors, key=lambda e: e.line or 0)
        super().__init__('\n'.join(str(e) for e in self.errors))
