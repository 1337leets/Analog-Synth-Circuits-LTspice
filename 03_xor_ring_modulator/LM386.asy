Version 4
SymbolType CELL
LINE Normal -32 -48 -32 48
LINE Normal -32 -48 48 0
LINE Normal -32 48 48 0
LINE Normal -64 -16 -32 -16
LINE Normal -64 16 -32 16
LINE Normal 48 0 64 0
LINE Normal 0 -64 0 -30
LINE Normal 0 64 0 30
LINE Normal -16 -64 -16 -38
LINE Normal 16 -64 16 -20
LINE Normal 16 64 16 20
LINE Normal -26 -16 -18 -16
LINE Normal -26 16 -18 16
LINE Normal -22 12 -22 20
TEXT -30 -72 Right 0 1
TEXT 22 -72 Left 0 8
TEXT 22 72 Left 0 7
WINDOW 0 32 -48 Left 2
WINDOW 3 32 48 Left 2
SYMATTR Prefix X
SYMATTR Value LM386
SYMATTR ModelFile synth_parts.lib
SYMATTR Description LM386 speaker amplifier, approximate transistor-level model. Pins 1 gain, 2 -in, 3 +in, 4 gnd, 5 out, 6 vs, 7 bypass, 8 gain
PIN -16 -64 NONE 8
PINATTR PinName g1
PINATTR SpiceOrder 1
PIN -64 -16 NONE 8
PINATTR PinName in-
PINATTR SpiceOrder 2
PIN -64 16 NONE 8
PINATTR PinName in+
PINATTR SpiceOrder 3
PIN 0 64 NONE 8
PINATTR PinName gnd
PINATTR SpiceOrder 4
PIN 64 0 NONE 8
PINATTR PinName out
PINATTR SpiceOrder 5
PIN 0 -64 NONE 8
PINATTR PinName vs
PINATTR SpiceOrder 6
PIN 16 64 NONE 8
PINATTR PinName byp
PINATTR SpiceOrder 7
PIN 16 -64 NONE 8
PINATTR PinName g8
PINATTR SpiceOrder 8
