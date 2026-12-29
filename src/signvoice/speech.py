"""Speak words on a background thread so video never waits for audio."""
import queue
import threading


class Speaker:
    def __init__(self):
        self.q: queue.Queue = queue.Queue()
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _run(self):
        while (word := self.q.get()) is not None:
            try:
                import pyttsx3
                e = pyttsx3.init()          # a fresh engine each time: reuse goes silent on Windows
                e.setProperty("rate", 165)
                e.say(word)
                e.runAndWait()
                del e
            except Exception as err:
                print(f"speech is off: {err}")
                return

    def say(self, word: str) -> None:
        self.q.put(word)

    def close(self) -> None:
        self.q.put(None)
        self.t.join(timeout=10)
