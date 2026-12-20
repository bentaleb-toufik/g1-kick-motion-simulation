# Derived torque-actuated G1 variant

Derived mechanically from the unmodified upstream g1.xml in this folder.
Only change: actuator type position -> motor, using each actuator's existing
orcerange as both control and force range. No inertial, geometric, joint
limit, contact or actuator-limit parameter was invented or changed.

The Menagerie model ships position actuators; the native C++ controller writes
torque to d.ctrl, so this derived variant is required for native torque control.
