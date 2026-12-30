Version 4
SymbolType CELL
RECTANGLE Normal -48 -48 48 48
LINE Normal -48 24 -36 32
LINE Normal -36 32 -48 40
TEXT -44 -32 Left 0 D
TEXT -32 32 Left 0 CLK
TEXT 44 -32 Right 0 Q
TEXT 44 32 Right 0 /Q
WINDOW 0 0 -56 Bottom 2
WINDOW 3 0 56 Top 1
SYMATTR Prefix X
SYMATTR Value HC74
SYMATTR ModelFile synth_parts.lib
SYMATTR Description 74HC74 D flip-flop (one of the 2 in the package, PRE/CLR tied to 5V). Pins D CLK Q Qn vcc gnd
PIN -48 -32 NONE 8
PINATTR PinName D
PINATTR SpiceOrder 1
PIN -48 32 NONE 8
PINATTR PinName CLK
PINATTR SpiceOrder 2
PIN 48 -32 NONE 8
PINATTR PinName Q
PINATTR SpiceOrder 3
PIN 48 32 NONE 8
PINATTR PinName Qn
PINATTR SpiceOrder 4
PIN 0 -48 NONE 8
PINATTR PinName vcc
PINATTR SpiceOrder 5
PIN 0 48 NONE 8
PINATTR PinName gnd
PINATTR SpiceOrder 6
