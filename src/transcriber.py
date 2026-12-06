from pathlib import Path

import speech_recognition as sr


class AudioTranscriber:
    """Универсальная обертка для работы с движками распознавания речи."""

    SUPPORTED_ENGINES = ("google", "sphinx")

    def __init__(self, recognizer=None):
        # Внедрение зависимости: можно передать свой (или тестовый) Recognizer
        self.recognizer = recognizer if recognizer is not None else sr.Recognizer()

    def _load_audio(self, file_path):
        """Проверка файла и захват аудио через AudioFile."""
        path = Path(file_path)
        if not path.is_file():
            raise FileNotFoundError(f"Аудиофайл не найден: {file_path}")

        with sr.AudioFile(str(path)) as source:
            return self.recognizer.record(source)

    def transcribe_file(self, file_path, language="ru-RU", engine="google"):
        """Базовая транскрибация: возвращает строку текста."""
        if engine not in self.SUPPORTED_ENGINES:
            raise ValueError(f"Неподдерживаемый движок: {engine}")

        audio = self._load_audio(file_path)

        try:
            if engine == "google":
                return self.recognizer.recognize_google(audio, language=language)
            return self.recognizer.recognize_sphinx(audio, language=language)
        except sr.UnknownValueError:
            return "Распознавание не удалось: речь неразборчива"
        except sr.RequestError as e:
            return f"Ошибка сервиса распознавания: {e}"

    def transcribe_with_confidence(self, file_path, language="ru-RU", min_confidence=0.8):
        """
        Транскрибация с проверкой уверенности через show_all=True.
        Возвращает dict: text, confidence, status.
        """
        audio = self._load_audio(file_path)

        try:
            result = self.recognizer.recognize_google(
                audio, language=language, show_all=True
            )
        except sr.UnknownValueError:
            return {"text": "", "confidence": 0.0, "status": "unknown_value"}
        except sr.RequestError as e:
            return {"text": "", "confidence": 0.0, "status": "request_error", "error": str(e)}

        # При show_all=True движок может вернуть {} или [] вместо dict
        if not isinstance(result, dict):
            return {"text": "", "confidence": 0.0, "status": "no_alternatives"}

        alternatives = result.get("alternative") or []
        if not alternatives:
            return {"text": "", "confidence": 0.0, "status": "no_alternatives"}

        best = alternatives[0]
        text = best.get("transcript", "")
        confidence = float(best.get("confidence", 0.0))

        status = "success" if confidence >= min_confidence else "low_confidence"
        return {"text": text, "confidence": confidence, "status": status}