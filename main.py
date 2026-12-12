import sys
import os
import wave
import struct
from transcriber import AudioTranscriber

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), 'src')))

def create_silent_wav(file_path: str, duration_sec: float = 2.0, sample_rate: int = 16000):
    #Создаёт тестовый WAV-файл с тишиной (для демонстрации обработки ошибок)
    num_samples = int(sample_rate * duration_sec)
    with wave.open(file_path, 'w') as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)  #16 бит
        wav_file.setframerate(sample_rate)
        # Записываем тишину (нули)
        for _ in range(num_samples):
            wav_file.writeframes(struct.pack('h', 0))
    print(f"Создан тестовый WAV-файл: {file_path} ({duration_sec} сек тишины)\n")
def main():
    print("Демонстрация работы SpeechRecognition\n")
    transcriber = AudioTranscriber()
    test_file = "test_silence.wav"
    #Обработка файла с тишиной
    print("ТЕСТ 1: Транскрибация файла с тишиной")
    create_silent_wav(test_file)
    result = transcriber.transcribe_file(test_file, language="ru-RU")
    print(f"Результат: {result}")
    print("(Ожидаемо: движок не нашёл речи и вернул сообщение об ошибке)\n")
    #Проверка уверенности на том же файле
    print("ТЕСТ 2: Проверка уверенности (confidence score)")
    confidence_result = transcriber.transcribe_with_confidence(test_file, min_confidence=0.8)
    print(f"Статус: {confidence_result['status']}")
    print(f"Текст: '{confidence_result['text']}'")
    print(f"Уверенность: {confidence_result['confidence']}\n")
    #Обработка несуществующего файла
    print("ТЕСТ 3: Обработка несуществующего файла")
    try:
        transcriber.transcribe_file("несуществующий_файл.wav")
    except FileNotFoundError as e:
        print(f"Поймано ожидаемое исключение: {e}\n")
    #Обработка нетестового файла
    print("ТЕСТ 4: Транскрибация реального аудиофайла")
    real_file = "recording.wav"
    if os.path.exists(real_file):
        print(f"Найден файл: {real_file}")
        result = transcriber.transcribe_file(real_file, language="ru-RU")
        print(f"Распознанный текст: {result}")
        print("\nПроверка уверенности:")
        confidence_result = transcriber.transcribe_with_confidence(real_file, min_confidence=0.8)
        print(f"  Статус: {confidence_result['status']}")
        print(f"  Текст: {confidence_result['text']}")
        print(f"  Уверенность: {confidence_result['confidence']:.2%}")
    else:
        print(f"Файл '{real_file}' не найден.")
        print("Чтобы протестировать реальное распознавание:")
        print("1. Запишите речь в файл recording.wav (например, через Audacity)")
        print("2. Положите файл рядом с main.py")
        print("3. Запустите python main.py снова/n")
    print("Демонстрация завершена!")
    if os.path.exists(test_file):
        os.remove(test_file)
if __name__ == "__main__":
    main()
