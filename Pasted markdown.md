/\*

  AMR Callbox MQTT Firmware for XIAO ESP32C5

  ------------------------------------------------------------

  Replaces direct Modbus TCP with MQTT.



  Publishes:

    hk/callbox/{BOX\_ID}/button

    hk/callbox/{BOX\_ID}/online

    hk/callbox/{BOX\_ID}/state



  Subscribes:

    hk/callbox/{BOX\_ID}/display



  Requires Arduino libraries:

    - PubSubClient

    - ArduinoJson

    - U8g2

\*/



\#include \<WiFi.h>

\#include \<PubSubClient.h>

\#include \<ArduinoJson.h>

\#include \<Wire.h>

\#include \<U8g2lib.h>



// =====================================================

// USER SETTINGS

// =====================================================



const uint8\_t BOX\_ID = 1;     // Set 1..20 for each callbox



const char\* WIFI\_SSID     = "AMR\_ROBO\_NETWORK";

const char\* WIFI\_PASSWORD = "hiroka07";



const bool USE\_STATIC\_IP = true;

IPAddress local\_IP(192, 168, 3, 201 + BOX\_ID);

IPAddress gateway(192, 168, 3, 1);

IPAddress subnet(255, 255, 255, 0);

IPAddress dns1(192, 168, 3, 1);



// MQTT broker on Node-RED / Mosquitto PC

IPAddress mqtt\_broker\_ip(192, 168, 3, 240);

const uint16\_t mqtt\_port = 1883;



// Leave empty for first test. Use later for production.

const char\* MQTT\_USERNAME = "";

const char\* MQTT\_PASSWORD = "";



const unsigned long WIFI\_RETRY\_INTERVAL\_MS = 3000;

const unsigned long MQTT\_RETRY\_INTERVAL\_MS = 3000;

const unsigned long HEARTBEAT\_INTERVAL\_MS  = 30000;

const unsigned long BUTTON\_LOCK\_MS         = 600;

const unsigned long REQUEST\_RETRY\_MS       = 1000;

const uint8\_t MAX\_REQUEST\_RETRIES          = 3;

const unsigned long TEMP\_MESSAGE\_MS        = 1400;



// =====================================================

// XIAO ESP32C3 PIN ASSIGNMENT

// =====================================================

// OLED: D4 SDA, D5 SCL

// Buttons: D1, D2, D3, D6, D7



const int OLED\_SDA\_PIN = D4;

const int OLED\_SCL\_PIN = D5;



const int PIN\_BTN\_CALL      = D1;  // B1

const int PIN\_BTN\_OKAZAKI   = D2;  // B2

const int PIN\_BTN\_MIZUSHIMA = D3;  // B3

const int PIN\_BTN\_SUZUKI    = D6;  // B4

const int PIN\_BTN\_NISSAN    = D7;  // B5



const int buttonPins[5] = {

  PIN\_BTN\_CALL,

  PIN\_BTN\_OKAZAKI,

  PIN\_BTN\_MIZUSHIMA,

  PIN\_BTN\_SUZUKI,

  PIN\_BTN\_NISSAN

};



// =====================================================

// DISPLAY / MQTT

// =====================================================



U8G2\_SSD1306\_128X64\_NONAME\_F\_HW\_I2C u8g2(U8G2\_R0, U8X8\_PIN\_NONE);

WiFiClient wifiClient;

PubSubClient mqtt(wifiClient);



char clientId[40];

char topicButton[64];

char topicDisplay[64];

char topicOnline[64];

char topicState[64];



unsigned long lastWiFiRetryMs = 0;

unsigned long lastMqttRetryMs = 0;

unsigned long lastHeartbeatMs = 0;

unsigned long inputLockUntil = 0;



bool pendingRequest = false;

char pendingRequestId[32] = "";

uint8\_t pendingButton = 0;

uint8\_t pendingRetryCount = 0;

unsigned long pendingLastSendMs = 0;



bool lastRawPressed[5];

bool stablePressed[5];

unsigned long lastDebounceMs[5];

const unsigned long debounceDelay = 40;



bool tempMessageActive = false;

unsigned long tempMessageUntil = 0;

char tempLine1[48] = "";

char tempLine2[48] = "";

char tempLine3[48] = "";

char statusLine1[48] = "起動中";

char statusLine2[48] = "MQTT待機";

char statusLine3[48] = "";

unsigned long lastStatusRxMs = 0;





// =====================================================

// HELPERS

// =====================================================



void copyText(char\* dst, size\_t size, const char\* src) {

  if (size == 0) return;

  strncpy(dst, src, size - 1);

  dst[size - 1] = '\0';

}



void drawScreen(const char\* line1, const char\* line2 = "", const char\* line3 = "") {

  u8g2.clearBuffer();



  u8g2.setFont(u8g2\_font\_b16\_t\_japanese1);

  u8g2.setCursor(0, 18);

  u8g2.print(line1);



  u8g2.setFont(u8g2\_font\_b10\_t\_japanese1);

  u8g2.setCursor(0, 40);

  u8g2.print(line2);



  u8g2.setCursor(0, 58);

  u8g2.print(line3);



  u8g2.sendBuffer();

}



void setTempMessage(const char\* line1,

                    const char\* line2 = "",

                    const char\* line3 = "",

                    unsigned long holdMs = TEMP\_MESSAGE\_MS) {

  copyText(tempLine1, sizeof(tempLine1), line1);

  copyText(tempLine2, sizeof(tempLine2), line2);

  copyText(tempLine3, sizeof(tempLine3), line3);

  tempMessageActive = true;

  tempMessageUntil = millis() + holdMs;

  drawScreen(tempLine1, tempLine2, tempLine3);

}



void updateStatusMessage(const char\* line1, const char\* line2 = "", const char\* line3 = "") {

  copyText(statusLine1, sizeof(statusLine1), line1);

  copyText(statusLine2, sizeof(statusLine2), line2);

  copyText(statusLine3, sizeof(statusLine3), line3);

  lastStatusRxMs = millis();



  // Draw immediately only when no short action message is active.

  if (!tempMessageActive && !pendingRequest) {

    drawScreen(statusLine1, statusLine2, statusLine3);

  }

}



bool validBoxId() {

  return BOX\_ID >= 1 && BOX\_ID <= 20;

}



void buildTopics() {

  snprintf(clientId, sizeof(clientId), "hk-callbox-%02u", BOX\_ID);

  snprintf(topicButton, sizeof(topicButton), "hk/callbox/%u/button", BOX\_ID);

  snprintf(topicDisplay, sizeof(topicDisplay), "hk/callbox/%u/display", BOX\_ID);

  snprintf(topicOnline, sizeof(topicOnline), "hk/callbox/%u/online", BOX\_ID);

  snprintf(topicState, sizeof(topicState), "hk/callbox/%u/state", BOX\_ID);

}



const char\* buttonLabel(uint8\_t idx) {

  switch (idx) {

    case 0: return "AMR 呼出";

    case 1: return "MMCおかざき向け";

    case 2: return "MMCみずしま向け";

    case 3: return "スズキ向け";

    case 4: return "日産向け";

    default: return "操作";

  }

}



// =====================================================

// WIFI

// =====================================================



void startWiFiConnect() {

  WiFi.mode(WIFI\_STA);

  WiFi.setSleep(false);

  WiFi.disconnect(true);

  delay(50);



  if (USE\_STATIC\_IP) {

    if (!WiFi.config(local\_IP, gateway, subnet, dns1)) {

      Serial.println("WiFi static IP config failed");

    }

  }



  WiFi.begin(WIFI\_SSID, WIFI\_PASSWORD);

}



void maintainWiFi() {

  if (WiFi.status() == WL\_CONNECTED) return;



  unsigned long now = millis();

  if (now - lastWiFiRetryMs >= WIFI\_RETRY\_INTERVAL\_MS) {

    lastWiFiRetryMs = now;

    Serial.println("WiFi reconnecting...");

    drawScreen("WiFi 接続中", "再接続中");

    startWiFiConnect();

  }

}



// =====================================================

// MQTT

// =====================================================



void publishOnline(bool online) {

  StaticJsonDocument<192> doc;

  doc["box\_id"] = BOX\_ID;

  doc["online"] = online;

  doc["ip"] = WiFi.localIP().toString();

  doc["rssi"] = WiFi.RSSI();

  doc["uptime\_ms"] = millis();



  char payload[192];

  serializeJson(doc, payload, sizeof(payload));

  mqtt.publish(topicOnline, payload, true);  // retained

}



void publishState() {

  StaticJsonDocument<256> doc;

  doc["box\_id"] = BOX\_ID;

  doc["online"] = true;

  doc["ip"] = WiFi.localIP().toString();

  doc["rssi"] = WiFi.RSSI();

  doc["uptime\_ms"] = millis();

  doc["pending\_request"] = pendingRequest;

  if (pendingRequest) doc["request\_id"] = pendingRequestId;



  char payload[256];

  serializeJson(doc, payload, sizeof(payload));

  mqtt.publish(topicState, payload, true);  // retained

}



bool publishButtonRequest(uint8\_t idx, const char\* requestId) {

  if (!mqtt.connected()) return false;



  StaticJsonDocument<256> doc;

  doc["request\_id"] = requestId;

  doc["box\_id"] = BOX\_ID;

  doc["button"] = idx;

  doc["label"] = buttonLabel(idx);

  doc["rssi"] = WiFi.RSSI();

  doc["ip"] = WiFi.localIP().toString();

  doc["uptime\_ms"] = millis();



  char payload[256];

  serializeJson(doc, payload, sizeof(payload));



  // PubSubClient publish is QoS 0. This firmware retries with the same request\_id

  // if no display response arrives. Node-RED ignores duplicate request\_id writes.

  bool ok = mqtt.publish(topicButton, payload, false);

  Serial.print("Publish button ");

  Serial.print(idx);

  Serial.print(" request\_id=");

  Serial.print(requestId);

  Serial.print(" result=");

  Serial.println(ok ? "OK" : "NG");

  return ok;

}



void mqttCallback(char\* topic, byte\* payload, unsigned int length) {

  char buf[384];

  if (length >= sizeof(buf)) length = sizeof(buf) - 1;

  memcpy(buf, payload, length);

  buf[length] = '\0';



  Serial.print("MQTT RX ");

  Serial.print(topic);

  Serial.print(" ");

  Serial.println(buf);



  StaticJsonDocument<384> doc;

  DeserializationError err = deserializeJson(doc, buf);

  if (err) {

    setTempMessage("MQTT解析NG", "JSON確認");

    return;

  }



  const char\* requestId = doc["request\_id"] | "";

  const char\* line1 = doc["line1"] | "";

  const char\* line2 = doc["line2"] | "";

  const char\* line3 = doc["line3"] | "";



  if (pendingRequest && strcmp(requestId, pendingRequestId) == 0) {

    pendingRequest = false;

    pendingRequestId[0] = '\0';

    pendingRetryCount = 0;

  }



  if (strlen(line1) > 0) {

    setTempMessage(line1, line2, line3, 2200);

  }

}



bool connectMqtt() {

  if (WiFi.status() != WL\_CONNECTED) return false;



  mqtt.setServer(mqtt\_broker\_ip, mqtt\_port);

  mqtt.setCallback(mqttCallback);

  mqtt.setBufferSize(512);



  StaticJsonDocument<128> willDoc;

  willDoc["box\_id"] = BOX\_ID;

  willDoc["online"] = false;

  char willPayload[128];

  serializeJson(willDoc, willPayload, sizeof(willPayload));



  bool ok;

  if (strlen(MQTT\_USERNAME) > 0) {

    ok = mqtt.connect(clientId, MQTT\_USERNAME, MQTT\_PASSWORD,

                      topicOnline, 1, true, willPayload);

  } else {

    ok = mqtt.connect(clientId, topicOnline, 1, true, willPayload);

  }



  if (!ok) {

    Serial.print("MQTT connect failed, state=");

    Serial.println(mqtt.state());

    return false;

  }



  mqtt.subscribe(topicDisplay, 1);

  publishOnline(true);

  publishState();



  Serial.println("MQTT connected");

  Serial.print("Subscribed: ");

  Serial.println(topicDisplay);



  setTempMessage("MQTT接続OK", clientId);

  return true;

}



void maintainMqtt() {

  if (WiFi.status() != WL\_CONNECTED) return;

  if (mqtt.connected()) return;



  unsigned long now = millis();

  if (now - lastMqttRetryMs >= MQTT\_RETRY\_INTERVAL\_MS) {

    lastMqttRetryMs = now;

    drawScreen("MQTT 接続中", "Broker再接続");

    connectMqtt();

  }

}



void retryPendingRequestIfNeeded() {

  if (!pendingRequest) return;

  if (!mqtt.connected()) return;



  unsigned long now = millis();

  if (now - pendingLastSendMs < REQUEST\_RETRY\_MS) return;



  if (pendingRetryCount >= MAX\_REQUEST\_RETRIES) {

    pendingRequest = false;

    pendingRequestId[0] = '\0';

    pendingRetryCount = 0;

    setTempMessage("応答なし", "再度操作して下さい");

    return;

  }



  pendingRetryCount++;

  pendingLastSendMs = now;

  publishButtonRequest(pendingButton, pendingRequestId);

}



// =====================================================

// DISPLAY STATUS

// =====================================================



void renderIdleScreen() {

  if (tempMessageActive) {

    if (millis() < tempMessageUntil) return;

    tempMessageActive = false;

  }



  if (WiFi.status() != WL\_CONNECTED) {

    drawScreen("WiFi 異常", "再接続中");

    return;

  }



  if (!mqtt.connected()) {

    drawScreen("MQTT 異常", "Broker再接続");

    return;

  }



  if (pendingRequest) {

    drawScreen("送信中", buttonLabel(pendingButton), pendingRequestId);

    return;

  }



  // Do not invent local AMR status here. Show the latest retained status

  // published by Node-RED. This prevents false "AMR 操作可" during moving.

  if (lastStatusRxMs == 0) {

    drawScreen("状態待機", "Gateway応答待ち");

    return;

  }



  drawScreen(statusLine1, statusLine2, statusLine3);

}



// =====================================================

// BUTTON LOGIC

// =====================================================



void handleButtonPress(uint8\_t idx) {

  if (millis() < inputLockUntil) return;

  inputLockUntil = millis() + BUTTON\_LOCK\_MS;



  if (WiFi.status() != WL\_CONNECTED) {

    setTempMessage("WiFi 異常", "再接続中");

    return;

  }



  if (!mqtt.connected()) {

    setTempMessage("MQTT 異常", "Broker再接続");

    return;

  }



  if (pendingRequest) {

    setTempMessage("処理中", "応答待ち");

    return;

  }



  snprintf(pendingRequestId, sizeof(pendingRequestId), "%u-%lu", BOX\_ID, millis());

  pendingButton = idx;

  pendingRetryCount = 0;

  pendingLastSendMs = millis();

  pendingRequest = true;



  bool ok = publishButtonRequest(idx, pendingRequestId);

  if (ok) {

    setTempMessage("送信中", buttonLabel(idx), pendingRequestId, 1000);

  } else {

    pendingRequest = false;

    pendingRequestId[0] = '\0';

    setTempMessage("送信NG", "MQTT確認");

  }

}



// =====================================================

// BUTTON SCAN

// =====================================================



void initButtons() {

  for (int i = 0; i < 5; i++) {

    pinMode(buttonPins[i], INPUT\_PULLUP);

    bool pressed = (digitalRead(buttonPins[i]) == LOW);

    lastRawPressed[i] = pressed;

    stablePressed[i] = pressed;

    lastDebounceMs[i] = millis();

  }

}



void scanButtons() {

  for (int i = 0; i < 5; i++) {

    bool rawPressed = (digitalRead(buttonPins[i]) == LOW);



    if (rawPressed != lastRawPressed[i]) {

      lastRawPressed[i] = rawPressed;

      lastDebounceMs[i] = millis();

    }



    if ((millis() - lastDebounceMs[i]) > debounceDelay) {

      if (stablePressed[i] != rawPressed) {

        stablePressed[i] = rawPressed;

        if (stablePressed[i]) {

          handleButtonPress(i);

        }

      }

    }

  }

}



// =====================================================

// SETUP / LOOP

// =====================================================



void setup() {

  Serial.begin(115200);

  delay(200);



  Wire.begin(OLED\_SDA\_PIN, OLED\_SCL\_PIN);

  u8g2.begin();

  u8g2.enableUTF8Print();



  if (!validBoxId()) {

    drawScreen("設定異常", "BOX\_ID確認");

    while (true) delay(1000);

  }



  buildTopics();

  initButtons();



  setTempMessage("起動中", clientId);

  startWiFiConnect();

}



void loop() {

  maintainWiFi();

  maintainMqtt();



  if (mqtt.connected()) {

    mqtt.loop();

  }



  scanButtons();

  retryPendingRequestIfNeeded();



  unsigned long now = millis();

  if (mqtt.connected() && now - lastHeartbeatMs >= HEARTBEAT\_INTERVAL\_MS) {

    lastHeartbeatMs = now;

    publishOnline(true);

    publishState();

  }



  renderIdleScreen();

  delay(5);

}
