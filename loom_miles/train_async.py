"""Forward to Miles' train_async.py with the Loom backend enabled."""

from .launch import launch

if __name__ == "__main__":
    launch("train_async.py")
