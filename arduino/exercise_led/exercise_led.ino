/**********************************************************************
 * exercise_led.ino
 *
 * Плата: Arduino Uno (FQBN arduino:avr:uno)
 * Назначение: LED-индикатор завершения комплекса упражнений.
 *             Связь с ПК (Python) по UART.
 *
 * Протокол (строки, разделитель '\n'):
 *   Python -> Arduino : START  — начать сессию (плата отвечает READY)
 *                       DONE   — комплекс завершён: LED горит 5 секунд
 *   Arduino -> Python : READY  — скетч инициализирован и готов
 *
 * Схема:
 *   LED -> резистор 220 Ом -> цифровой пин LED_PIN (дефолт D13)
 *   RX  -> D0, TX -> D1 (стандартный UART 5V)
 *
 * Сборка/загрузка: arduino-cli (см. tools/build_arduino.bat и настройки в GUI)
 ********************************************************************/

/* ----------------------------- НАСТРОЙКИ -------------------------- */
#define LED_PIN         13      // пин LED (информационно: для Uno по умолчанию D13)
#define BAUD_RATE       115200  // скорость UART — должна совпадать с Python
#define DONE_LED_TIME   5000UL  // сколько мс горит LED по команде DONE
#define LINE_BUF_SIZE   64      // размер буфера строки из UART

/* ----------------------------- ФЛАГИ ------------------------------ */
#define DEBUG           1       // 1 — печатать отладку в UART, 0 — тихо

/* ----------------------------- ТИПЫ -------------------------------- */
typedef enum {
  STATE_IDLE = 0,   // ждём START
  STATE_ACTIVE,     // сессия идёт, ждём DONE
  STATE_LED_ON      // LED горит (тайминг DONE_LED_TIME)
} State_t;

/* ----------------------------- ГЛОБАЛЬНЫЕ -------------------------- */
static volatile State_t g_state = STATE_IDLE;
static volatile unsigned long g_led_on_ms = 0UL;
static volatile unsigned long g_led_until = 0UL;

static char g_line_buf[LINE_BUF_SIZE];
static uint8_t g_line_len = 0;

/* ----------------------------- ФУНКЦИИ ----------------------------- */
static void uart_rx_char(char c);
static void process_line(void);
static void set_state(State_t s);

/* Сброс накопленной строки */
static void line_reset(void)
{
  g_line_len = 0;
  g_line_buf[0] = '\0';
}

/* Обработка целой строки из UART (START / DONE) */
static void process_line(void)
{
  char *line = g_line_buf;

#if DEBUG
  Serial.print("RX: ");
  Serial.println(line);
#endif

  if (strcmp(line, "START") == 0)
  {
    /* Начало сессии: сообщаем готовности */
    set_state(STATE_ACTIVE);
    Serial.println("READY");
  }
  else if (strcmp(line, "DONE") == 0)
  {
    /* Комплекс завершён: LED на DONE_LED_TIME мс */
    g_led_on_ms = millis();
    g_led_until = g_led_on_ms + DONE_LED_TIME;
    set_state(STATE_LED_ON);
    digitalWrite(LED_PIN, HIGH);
  }
  /* прочие строки (мусор, отладка) — игнорируем */
}

/* Приём одного символа (из Serial.read(), вызывается в loop) */
static void uart_rx_char(char c)
{
  if (c == '\n' || c == '\r')
  {
    if (g_line_len > 0)
    {
      g_line_buf[g_line_len] = '\0';
      process_line();
      line_reset();
    }
  }
  else
  {
    if (g_line_len < (LINE_BUF_SIZE - 1))
    {
      g_line_buf[g_line_len++] = c;
    }
    /* переполнение — дожидаемся '\n', строку бросаем */
  }
}

/* Смена состояния */
static void set_state(State_t s)
{
  g_state = s;
}

/* ----------------------------- SETUP -------------------------------- */
void setup()
{
  Serial.begin(BAUD_RATE);
  pinMode(LED_PIN, OUTPUT);
  digitalWrite(LED_PIN, LOW);
  line_reset();
  set_state(STATE_IDLE);

#if DEBUG
  Serial.println("exercise_led: boot");
#endif
  /* Сразу сообщаем, что скетч жив (Python может прислать START позже) */
  Serial.println("READY");
}

/* ----------------------------- LOOP --------------------------------- */
void loop()
{
  /* приём UART */
  while (Serial.available() > 0)
  {
    uart_rx_char((char)Serial.read());
  }

  /* тайминг DONE: LED горит DONE_LED_TIME мс и гаснет */
  if (g_state == STATE_LED_ON)
  {
    if ((long)(millis() - g_led_until) >= 0L)
    {
      digitalWrite(LED_PIN, LOW);
      set_state(STATE_ACTIVE); /* после LED продолжаем ждать новый DONE */
#if DEBUG
      Serial.println("LED off (done timer expired)");
#endif
    }
  }
}