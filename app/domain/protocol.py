"""Arduino-протокол: чистая строковая машина (без pyserial).

Протокол (строки, '\n'):
    Python -> Arduino :  START\n  (начать сессию)      DONE\n (контур завершён, LED 5 c)
    Arduino -> Python :  READY\n  (скетч готов)

Доменная часть — только разбор/генерация строк; транспорт (pyserial,
subprocess arduino-cli) живёт в adapters/arduino.py. Так протокол
тестируется без железа и меняется отдельно от связи.
"""
from __future__ import annotations

from typing import List, Optional

# --- команды Python -> Arduino (генерируем) --------------------------------
CMD_START = "START\n"   # начать сессию
CMD_DONE = "DONE\n"     # контур завершён: Arduino зажигает LED на 5 секунд

# --- сообщения Arduino -> Python (разбираем) -------------------------------
MSG_READY = "READY"     # скетч инициализирован, готов к работе

#: Допустимые сообщения от Arduino (всё остальное игнорируем)
KNOWN_MESSAGES = frozenset({MSG_READY})

# Макс. длина строки от платы — защита от «мусора» в порту
MAX_LINE_LEN = 64


class ArduinoProtocol:
    """Накапливает байты/текст и выдает целые сообщения Arduino.

    Использование:
        proto = ArduinoProtocol()
        for msg in proto.feed(chunk_text):
            ...  # "READY" и т.п.
        line = proto.cmd_start()   # "START\\n" — отправить
    """

    def __init__(self) -> None:
        self._buf = ""

    def reset(self) -> None:
        self._buf = ""

    # --- Arduino -> Python ---------------------------------------------------
    def feed(self, text: str) -> List[str]:
        """Пропустить очередной кусок текста из порта.

        Возвращает список распознанных сообщений (KNOWN_MESSAGES).
        Неизвестные строки (шум, мусор при подключении) отбрасываются.
        Разделитель — '\n'; '\r' (CRLF) убирается.
        """
        if not text:
            return []
        self._buf += text.replace("\r", "")
        found: List[str] = []
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            line = line.strip().upper()
            if not line:
                continue
            if len(line) > MAX_LINE_LEN:
                continue  # мусор/переполнение — игнор
            if line in KNOWN_MESSAGES:
                found.append(line)
        # защита от разрастания буфера (порт вешается без \n)
        if len(self._buf) > MAX_LINE_LEN * 4:
            self._buf = ""
        return found

    # --- Python -> Arduino ---------------------------------------------------
    @staticmethod
    def cmd_start() -> str:
        return CMD_START

    @staticmethod
    def cmd_done() -> str:
        return CMD_DONE