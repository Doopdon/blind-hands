// === Motor pin map ===
// Motor R
const int EN_R  = 9;   // PWM
const int IN1_R = 8;
const int IN2_R = 7;

// Motor G
const int EN_G  = 10;  // PWM
const int IN1_G = 4;
const int IN2_G = 3;

// Motor B
const int EN_B  = 5;   // PWM
const int IN1_B = 12;
const int IN2_B = 11;

void setupMotor(int en, int in1, int in2) {
  pinMode(en, OUTPUT);
  pinMode(in1, OUTPUT);
  pinMode(in2, OUTPUT);

  // Default direction forward
  digitalWrite(in1, HIGH);
  digitalWrite(in2, LOW);

  analogWrite(en, 0);  // start stopped
}

void setup() {
  Serial.begin(9600);

  setupMotor(EN_R, IN1_R, IN2_R);
  setupMotor(EN_G, IN1_G, IN2_G);
  setupMotor(EN_B, IN1_B, IN2_B);

  Serial.println("Send R G B values (0–255 each)");
}

// Helper: set motor speed
void setMotor(int en, int speed) {
  speed = constrain(speed, 0, 255);
  analogWrite(en, speed);
}

void loop() {
  // Expect input like:  120 200 50
  if (Serial.available()) {
    int r = Serial.parseInt();
    int g = Serial.parseInt();
    int b = Serial.parseInt();

    if (Serial.read() == '\n') {
      // Apply speeds
      setMotor(EN_R, r);
      setMotor(EN_G, g);
      setMotor(EN_B, b);

      Serial.print("R="); Serial.print(r);
      Serial.print(" G="); Serial.print(g);
      Serial.print(" B="); Serial.println(b);
    }
  }
}
