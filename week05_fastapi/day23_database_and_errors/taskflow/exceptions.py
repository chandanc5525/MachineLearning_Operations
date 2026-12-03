class TaskNotFoundError(Exception):
    """Raised anywhere in the code; turned into a 404 by one global handler in main.py."""

    def __init__(self, task_id: int):
        self.task_id = task_id
