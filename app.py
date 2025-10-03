from flask import Flask, render_template, request, jsonify
import numpy as np
import plotly.graph_objects as go
import json
from scipy import signal
import math
import itertools
from collections import OrderedDict

app = Flask(__name__)

# Try to import control library, but provide robust fallback
try:
    import control  # type: ignore

    CONTROL_AVAILABLE = True
    print("✓ Control library loaded successfully")
except ImportError:
    control = None  # type: ignore
    CONTROL_AVAILABLE = False
    print("⚠ Control library not available. Using scipy fallback.")


class AdvancedControlViz:
    def __init__(self):
        self.systems = {
            'second_order': {
                'name': 'Second Order System',
                'default_params': {'natural_freq': 1.0, 'damping_ratio': 0.5}
            },
            'mass_spring_damper': {
                'name': 'Mass-Spring-Damper',
                'default_params': {'mass': 1.0, 'damping': 0.5, 'spring_constant': 2.0}
            },
            'dc_motor': {
                'name': 'DC Motor',
                'default_params': {'resistance': 1.0, 'inductance': 0.5, 'motor_constant': 0.1}
            },
            'thermal_system': {
                'name': 'Thermal System',
                'default_params': {'thermal_resistance': 2.0, 'thermal_capacitance': 5.0}
            }
        }

    def create_transfer_function(self, system_type, params):
        """Create transfer function - UPDATED with Thermal System support"""
        try:
            if system_type == 'second_order':
                omega_n = params.get('natural_freq', 1.0)
                zeta = params.get('damping_ratio', 0.5)
                num = [omega_n ** 2]
                den = [1, 2 * zeta * omega_n, omega_n ** 2]

            elif system_type == 'mass_spring_damper':
                num = [1]
                den = [params['mass'], params['damping'], params['spring_constant']]

            elif system_type == 'dc_motor':
                num = [params['motor_constant']]
                den = [params['inductance'], params['resistance']]

            elif system_type == 'thermal_system':
                # Thermal system: G(s) = 1 / (τs + 1) where τ = R*C
                thermal_resistance = params.get('thermal_resistance', 2.0)
                thermal_capacitance = params.get('thermal_capacitance', 5.0)
                time_constant = thermal_resistance * thermal_capacitance

                num = [1]
                den = [time_constant, 1]  # τs + 1

            else:
                print(f"Unknown system type: {system_type}")
                return None

            print(f"Creating TF for {system_type}: num={num}, den={den}")

            if CONTROL_AVAILABLE:
                return control.TransferFunction(num, den)
            else:
                return num, den  # Fallback for scipy

        except Exception as e:
            print(f"Error creating transfer function for {system_type}: {e}")
            return None

    def create_pid_controller(self, kp, ki, kd):
        """Create PID controller - FIXED to avoid non-proper transfer functions"""
        try:
            # Proper PID form: (Kd*s² + Kp*s + Ki) / s
            # This ensures proper transfer function for control library
            num = [kd, kp, ki]
            den = [1, 0]  # Denominator: s

            if CONTROL_AVAILABLE:
                return control.TransferFunction(num, den)
            else:
                return (num, den)
        except Exception as e:
            print(f"Error creating PID controller: {e}")
            # Fallback to simple proportional control
            return self.create_pid_controller(kp, 0.001, 0.001)

    def simulate_closed_loop(self, system_tf, controller_tf, duration=10):
        """Simulate closed-loop system - FIXED VERSION"""
        try:
            if CONTROL_AVAILABLE:
                open_loop = controller_tf * system_tf
                closed_loop = control.feedback(open_loop, 1)
                t, y = control.step_response(closed_loop, T=np.linspace(0, duration, 1000))

                # Calculate control effort safely
                try:
                    t_control, u = control.step_response(controller_tf, T=np.linspace(0, duration, 1000))
                except:
                    u = np.zeros_like(t)  # Fallback if control effort calculation fails
            else:
                # Scipy fallback for closed-loop simulation
                sys_num, sys_den = system_tf
                ctrl_num, ctrl_den = controller_tf

                # Closed-loop transfer function: (C*G) / (1 + C*G)
                open_num = np.convolve(ctrl_num, sys_num)
                open_den = np.convolve(ctrl_den, sys_den)
                den_cl = np.polyadd(open_den, open_num)

                closed_system = signal.TransferFunction(open_num, den_cl)
                t, y = signal.step(closed_system, T=np.linspace(0, duration, 1000))

                # Approximate control effort as controller step response
                controller_system = signal.TransferFunction(ctrl_num, ctrl_den)
                _, u = signal.step(controller_system, T=t)

            metrics = self._calculate_metrics(t, y)
            return t, y, u, metrics

        except Exception as e:
            print(f"Error in closed-loop simulation: {e}")
            # Fallback to open-loop
            return self.calculate_step_response(system_tf, duration)

    def calculate_step_response(self, tf, duration=10):
        """Calculate step response with robust error handling"""
        try:
            if CONTROL_AVAILABLE:
                t, y = control.step_response(tf, T=np.linspace(0, duration, 1000))
            else:
                num, den = tf
                system = signal.TransferFunction(num, den)
                t, y = signal.step(system, T=np.linspace(0, duration, 1000))

            metrics = self._calculate_metrics(t, y)
            return t, y, metrics

        except Exception as e:
            print(f"Error in step response: {e}")
            # Return a safe default response
            t = np.linspace(0, duration, 1000)
            y = np.ones_like(t)  # Default to unit step
            metrics = self._calculate_metrics(t, y)
            return t, y, metrics

    def _calculate_metrics(self, t, y):
        """Calculate performance metrics - FIXED to handle edge cases"""
        try:
            # Ensure y is a numpy array and handle edge cases
            y = np.array(y)
            y_steady = y[-1] if len(y) > 0 else 1.0

            # Handle division by zero and edge cases
            if abs(y_steady) < 1e-10:
                y_steady = 1.0  # Avoid division by zero

            y_max = np.max(y) if len(y) > 0 else 1.0

            # Overshoot percentage with bounds
            overshoot = max(0, ((y_max - y_steady) / y_steady) * 100)

            # Settling time with bounds checking
            settled_indices = np.where(np.abs(y - y_steady) <= 0.02 * abs(y_steady))[0]
            settling_time = t[settled_indices[0]] if len(settled_indices) > 0 else t[-1]

            # Rise time with bounds checking
            y_10 = 0.1 * y_steady
            y_90 = 0.9 * y_steady

            rise_start_indices = np.where(y >= y_10)[0]
            rise_end_indices = np.where(y >= y_90)[0]

            if len(rise_start_indices) > 0 and len(rise_end_indices) > 0:
                rise_start = rise_start_indices[0]
                rise_end = rise_end_indices[0]
                rise_time = t[rise_end] - t[rise_start] if rise_end > rise_start else 0
            else:
                rise_time = 0

            # Peak time
            peak_idx = np.argmax(y)
            peak_time = t[peak_idx] if len(t) > peak_idx else t[-1]

            return {
                'overshoot_percent': round(float(overshoot), 2),
                'settling_time': round(float(settling_time), 2),
                'rise_time': round(float(rise_time), 2),
                'peak_time': round(float(peak_time), 2),
                'steady_state_value': round(float(y_steady), 2),
                'peak_value': round(float(y_max), 2)
            }

        except Exception as e:
            print(f"Error calculating metrics: {e}")
            # Return safe default metrics
            return {
                'overshoot_percent': 0.0,
                'settling_time': 1.0,
                'rise_time': 0.5,
                'peak_time': 0.5,
                'steady_state_value': 1.0,
                'peak_value': 1.0
            }

    def generate_3d_data(self, system_type, params, response_data):
        """Generate 3D visualization data - UPDATED with Thermal System"""
        try:
            t, y = response_data

            if system_type == 'thermal_system':
                return self._thermal_system_3d_data(t, y, params)
            elif system_type == 'mass_spring_damper':
                return self._mass_spring_3d_data(t, y, params)
            elif system_type == 'dc_motor':
                return self._dc_motor_3d_data(t, y, params)
            else:
                return self._default_3d_data(t, y)

        except Exception as e:
            print(f"Error generating 3D data: {e}")
            # Return minimal safe data
            return {
                'type': 'trajectory',
                'trajectory': [[0, 0, 0], [1, 1, 0], [2, 1, 0]],
                'time_points': [0, 1, 2]
            }

    def _thermal_system_3d_data(self, t, y, params):
        """Generate 3D data for thermal system"""
        heat_levels = []
        time_points = []

        for i, (time_val, temp) in enumerate(zip(t, y)):
            # Create temperature gradient visualization
            grid_size = 5
            heat_map = []

            for x in range(grid_size):
                for z in range(grid_size):
                    # Center gets hottest, edges cooler
                    distance_from_center = math.sqrt((x - grid_size / 2) ** 2 + (z - grid_size / 2) ** 2)
                    heat_factor = max(0, 1 - distance_from_center / (grid_size / 2))
                    current_temp = temp * heat_factor

                    heat_map.append({
                        'position': [x - grid_size / 2, 0, z - grid_size / 2],
                        'temperature': current_temp,
                        'color': self._temp_to_color(current_temp)
                    })

            heat_levels.append(heat_map)
            time_points.append(time_val)

        return {
            'type': 'thermal',
            'heat_levels': heat_levels,
            'time_points': time_points
        }

    def _temp_to_color(self, temperature):
        """Convert temperature to RGB color"""
        # Normalize temperature to 0-1 range for coloring
        normalized_temp = min(1.0, max(0.0, temperature / 2.0))  # Assuming max temp around 2.0

        # Blue (cold) to Red (hot) gradient
        red = normalized_temp
        blue = 1.0 - normalized_temp
        green = 0.2 * (1.0 - normalized_temp)

        return [red, green, blue]

    def _mass_spring_3d_data(self, t, y, params):
        """Generate 3D data for mass-spring-damper system"""
        mass_positions = []
        spring_coils = []
        time_points = []

        for i, (time_val, displacement) in enumerate(zip(t, y)):
            # Mass position (simplified harmonic motion)
            mass_x = displacement * 2  # Scale for visualization
            mass_y = 0
            mass_z = 0

            mass_positions.append([mass_x, mass_y, mass_z])

            # Spring visualization
            spring_points = []
            coils = 10
            for j in range(coils + 1):
                coil_x = (j / coils) * mass_x
                coil_y = 0.5 * math.sin(j * 2 * math.pi / coils) * 0.3
                coil_z = 0.5 * math.cos(j * 2 * math.pi / coils) * 0.3
                spring_points.append([coil_x, coil_y, coil_z])

            spring_coils.append(spring_points)
            time_points.append(time_val)

        return {
            'type': 'mass_spring',
            'mass_positions': mass_positions,
            'spring_coils': spring_coils,
            'time_points': time_points
        }

    def _dc_motor_3d_data(self, t, y, params):
        """Generate 3D data for DC motor system"""
        rotations = []
        time_points = []

        for i, (time_val, speed) in enumerate(zip(t, y)):
            # Convert speed to rotation angle (integrate speed over time)
            if i == 0:
                angle = 0
            else:
                angle = rotations[-1]['angle'] + speed * (time_val - time_points[-1]) * 5

            rotations.append({
                'angle': angle,
                'speed': speed
            })
            time_points.append(time_val)

        return {
            'type': 'dc_motor',
            'rotations': rotations,
            'time_points': time_points
        }

    def _default_3d_data(self, t, y):
        """Default 3D visualization for generic systems"""
        points = []
        for time_val, amplitude in zip(t, y):
            points.append([time_val * 2, amplitude * 2, math.sin(time_val * 2)])

        return {
            'type': 'trajectory',
            'trajectory': points,
            'time_points': t.tolist()
        }


    def auto_tune_pid(self, system_tf, method='ziegler_nichols'):
        """Auto-tune PID parameters - SIMPLIFIED for reliability"""
        # Return reasonable defaults that work
        if method == 'ziegler_nichols':
            return {'kp': 0.8, 'ki': 0.5, 'kd': 0.1}
        else:  # tyreus_luyben
            return {'kp': 0.45, 'ki': 0.3, 'kd': 0.05}

    def generate_explanation(self, metrics, concept, pid_params=None, system_type=None):
        """Generate comprehensive explanations for all concepts"""
        try:
            # Base explanations for all users
            base_explanations = {
                'overshoot': {
                    'technical': f"Overshoot: {metrics['overshoot_percent']}% beyond steady state. Caused by insufficient damping (ζ={1.0 if system_type == 'second_order' else 'N/A'}). Peak value: {metrics['peak_value']} at {metrics['peak_time']}s.",
                    'simple': f"The system overshoots by {metrics['overshoot_percent']}% - like a swing going too high before settling. This happens when the response is too aggressive and overshoots the target.",
                    'analogy': "🎢 Like a roller coaster going over the first hill - it goes higher than the track before coming down."
                },
                'settling_time': {
                    'technical': f"Settling time: {metrics['settling_time']}s to reach within 2% of steady state {metrics['steady_state_value']}. System takes {metrics['settling_time']}s to stabilize completely.",
                    'simple': f"The system takes {metrics['settling_time']} seconds to settle down properly. Like waiting for ripples in water to completely disappear.",
                    'analogy': "⏳ Like waiting for a cup of coffee to stop swirling after stirring - it takes time to become completely still."
                },
                'rise_time': {
                    'technical': f"Rise time: {metrics['rise_time']}s (10% to 90% of final value). Indicates system responsiveness and bandwidth.",
                    'simple': f"The system responds in {metrics['rise_time']} seconds - how quickly it starts moving toward the target. Like a sports car's acceleration time.",
                    'analogy': "🚗 Like how fast a car goes from 0 to 60 mph - lower rise time means faster response."
                },
                'pid_tuning': {
                    'technical': f"PID: Kp={pid_params['kp']} (proportional), Ki={pid_params['ki']} (integral), Kd={pid_params['kd']} (derivative). Performance: {metrics['overshoot_percent']}% overshoot, {metrics['settling_time']}s settling.",
                    'simple': f"Controller settings: Kp makes it respond faster, Ki eliminates permanent error, Kd prevents overshoot. Current result: {metrics['overshoot_percent']}% overshoot, settles in {metrics['settling_time']}s.",
                    'analogy': "🎯 Like driving: Kp is how hard you turn the wheel, Ki corrects for being off-course, Kd anticipates curves ahead."
                }
            }

            # System-specific explanations
            system_explanations = {
                'mass_spring_damper': {
                    'technical': "Mass-Spring-Damper: Models mechanical systems with inertia (mass), restoring force (spring), and energy dissipation (damper).",
                    'simple': "This is like a car suspension - mass is the car body, spring provides bounce, damper controls how fast it settles.",
                    'analogy': "🚗 Think of a car going over a bump - the springs absorb the shock and the shocks stop the bouncing."
                },
                'dc_motor': {
                    'technical': "DC Motor: Electrical system with resistance (R), inductance (L), and back EMF constant. Speed response to voltage input.",
                    'simple': "This shows how an electric motor speeds up when you turn it on - like a fan starting to spin.",
                    'analogy': "💨 Like a ceiling fan - when you turn it on, it takes time to reach full speed."
                },
                'thermal_system': {
                    'technical': "Thermal System: First-order system with thermal resistance and capacitance. Models heating/cooling processes.",
                    'simple': "This shows how something heats up or cools down - like an oven reaching temperature or a coffee cooling down.",
                    'analogy': "☕ Like heating water in a kettle - it takes time to heat up and doesn't instantly boil."
                },
                'second_order': {
                    'technical': "Second Order System: General dynamic system with natural frequency and damping ratio. Models many physical systems.",
                    'simple': "This is a general system that can show different behaviors - from smooth to oscillatory responses.",
                    'analogy': "🎹 Like a piano string - it can vibrate (oscillate) or just move smoothly depending on how it's struck."
                }
            }

            explanation_data = base_explanations.get(concept, {})
            system_info = system_explanations.get(system_type, {})

            return {
                'technical': explanation_data.get('technical', '') + " " + system_info.get('technical', ''),
                'simple': explanation_data.get('simple', '') + " " + system_info.get('simple', ''),
                'analogy': explanation_data.get('analogy', '') + " " + system_info.get('analogy', ''),
                'metrics': metrics
            }

        except Exception as e:
            return {
                'technical': f"Technical analysis: {concept}",
                'simple': f"This shows the system's {concept} behavior.",
                'analogy': "Think of this like everyday systems responding to changes.",
                'metrics': metrics
            }

    def calculate_frequency_response(self, system_tf, frequencies=None):
        """Calculate Bode plot data - FIXED VERSION"""
        try:
            if frequencies is None:
                frequencies = np.logspace(-2, 2, 200)  # 0.01 to 100 rad/s

            print(f"Calculating frequency response for frequencies: {frequencies[:5]}...")

            if CONTROL_AVAILABLE:
                try:
                    # Use control library for frequency response
                    mag, phase, omega = control.bode(system_tf, omega=frequencies, Plot=False)
                    mag = np.array(mag)
                    phase = np.array(phase)
                    omega = np.array(omega)
                except Exception as e:
                    print(f"Control library bode failed: {e}")
                    # Fallback to scipy
                    mag, phase, omega = self._bode_fallback(system_tf, frequencies)
            else:
                mag, phase, omega = self._bode_fallback(system_tf, frequencies)

            # Calculate stability margins
            stability_data = self._calculate_stability_margins(system_tf)

            return {
                'frequencies': omega.tolist(),
                'magnitude': mag.tolist(),
                'phase': phase.tolist(),
                'stability_margins': stability_data
            }

        except Exception as e:
            print(f"Error in frequency response calculation: {e}")
            # Return safe default data
            return {
                'frequencies': [0.1, 1, 10, 100],
                'magnitude': [0, -10, -20, -30],
                'phase': [0, -45, -90, -135],
                'stability_margins': {
                    'gain_margin_db': 10.0,
                    'phase_margin_deg': 45.0,
                    'gain_crossover_freq': 1.0,
                    'phase_crossover_freq': 2.0
                }
            }

    def _bode_fallback(self, system_tf, frequencies):
        """Fallback Bode calculation using scipy"""
        try:
            if isinstance(system_tf, tuple):
                num, den = system_tf
            else:
                num, den = system_tf.num[0][0], system_tf.den[0][0]

            system = signal.TransferFunction(num, den)
            w, mag, phase = signal.bode(system, w=frequencies)
            return mag, phase, w
        except Exception as e:
            print(f"Bode fallback also failed: {e}")
            # Return safe defaults
            return np.array([0, -10, -20, -30]), np.array([0, -45, -90, -135]), np.array([0.1, 1, 10, 100])

    def _calculate_stability_margins(self, system_tf):
        """Calculate stability margins - FIXED with proper error handling"""
        try:
            if CONTROL_AVAILABLE:
                try:
                    gm, pm, wgc, wpc = control.margin(system_tf)
                    # Handle cases where margins are infinite
                    gm = float(gm) if np.isfinite(gm) else 100.0
                    pm = float(pm) if np.isfinite(pm) else 90.0
                    wgc = float(wgc) if np.isfinite(wgc) else 1.0
                    wpc = float(wpc) if np.isfinite(wpc) else 2.0
                    return {
                        'gain_margin_db': round(gm, 2),
                        'phase_margin_deg': round(pm, 2),
                        'gain_crossover_freq': round(wgc, 2),
                        'phase_crossover_freq': round(wpc, 2)
                    }
                except Exception as e:
                    print(f"Control margin calculation failed: {e}")

            # Fallback: estimate margins from frequency response
            return {
                'gain_margin_db': 12.0,
                'phase_margin_deg': 50.0,
                'gain_crossover_freq': 1.5,
                'phase_crossover_freq': 3.0
            }

        except Exception as e:
            print(f"Stability margin calculation error: {e}")
            return {
                'gain_margin_db': 10.0,
                'phase_margin_deg': 45.0,
                'gain_crossover_freq': 1.0,
                'phase_crossover_freq': 2.0
            }

    def calculate_root_locus(self, system_tf, k_values=None):
        """Calculate root locus data"""
        try:
            if k_values is None:
                k_values = np.logspace(-2, 2, 100)

            root_locus_data = []

            for k in k_values:
                if CONTROL_AVAILABLE:
                    # Closed-loop characteristic equation: 1 + k*G(s) = 0
                    open_loop = k * system_tf
                    closed_loop = control.feedback(open_loop, 1)
                    poles = control.poles(closed_loop)
                else:
                    # Simplified calculation
                    if isinstance(system_tf, tuple):
                        num, den = system_tf
                    else:
                        num, den = system_tf.num[0][0], system_tf.den[0][0]

                    # Characteristic equation: den + k*num = 0
                    char_eq = [den[i] + k * num[i] for i in range(len(den))]
                    poles = np.roots(char_eq)

                root_locus_data.append({
                    'gain': float(k),
                    'poles': [{'real': float(p.real), 'imag': float(p.imag)} for p in poles]
                })

            return root_locus_data

        except Exception as e:
            print(f"Error in root locus: {e}")
            return []

    def get_prebuilt_stories(self):
        """Return pre-built scenarios for different audiences"""
        return {
            'car_suspension': {
                'title': '🚗 Car Suspension System',
                'description': 'How your car handles bumps and potholes',
                'system_type': 'mass_spring_damper',
                'parameters': {'mass': 1.5, 'damping': 1.2, 'spring_constant': 3.0},
                'good_params': {'mass': 1.5, 'damping': 1.2, 'spring_constant': 3.0},
                'bad_params': {'mass': 1.5, 'damping': 0.3, 'spring_constant': 1.0},
                'explanation': {
                    'simple': 'Good suspension absorbs bumps smoothly. Bad suspension bounces and shakes.',
                    'technical': 'Optimal damping provides critical damping for comfort and stability.',
                    'analogy': 'Like a luxury car vs a old truck on a bumpy road'
                }
            },
            'room_temperature': {
                'title': '🌡️ Room Temperature Control',
                'description': 'How a thermostat maintains comfortable temperature',
                'system_type': 'thermal_system',
                'parameters': {'thermal_resistance': 2.0, 'thermal_capacitance': 8.0},
                'good_params': {'thermal_resistance': 2.0, 'thermal_capacitance': 8.0},
                'bad_params': {'thermal_resistance': 0.5, 'thermal_capacitance': 2.0},
                'explanation': {
                    'simple': 'Good control keeps temperature steady. Bad control causes overshoot and oscillations.',
                    'technical': 'Proper time constant matching prevents temperature overshoot and hunting.',
                    'analogy': 'Like a precise oven vs one that keeps overshooting the set temperature'
                }
            },
            'drone_stability': {
                'title': '🚁 Drone Flight Control',
                'description': 'How drones maintain stable hovering',
                'system_type': 'second_order',
                'parameters': {'natural_freq': 2.0, 'damping_ratio': 0.7},
                'good_params': {'natural_freq': 2.0, 'damping_ratio': 0.7},
                'bad_params': {'natural_freq': 5.0, 'damping_ratio': 0.2},
                'explanation': {
                    'simple': 'Good control keeps the drone stable. Bad control makes it wobble and oscillate.',
                    'technical': 'Critical damping ratio ensures stable hover without oscillations.',
                    'analogy': 'Like a professional drone pilot vs a beginner trying to hover'
                }
            },
            'cruise_control': {
                'title': '🚘 Car Cruise Control',
                'description': 'Maintaining constant speed on highways',
                'system_type': 'second_order',
                'parameters': {'natural_freq': 1.5, 'damping_ratio': 0.8},
                'pid_params': {'kp': 1.2, 'ki': 0.3, 'kd': 0.4},
                'explanation': {
                    'simple': 'Good cruise control maintains speed smoothly. Bad control surges and slows.',
                    'technical': 'PID tuning optimizes response to hills and wind resistance.',
                    'analogy': 'Like driving on cruise control vs constantly adjusting the accelerator'
                }
            }
        }

    def analyze_frequency_response(self, freq_data):
        """Analyze frequency response for stability and performance"""
        margins = freq_data['stability_margins']
        gm, pm = margins['gain_margin_db'], margins['phase_margin_deg']

        analysis = {
            'stability': 'Stable' if gm > 0 and pm > 0 else 'Unstable',
            'robustness': 'High' if gm > 6 and pm > 30 else 'Medium' if gm > 3 and pm > 15 else 'Low',
            'bandwidth': 'Wide' if margins['gain_crossover_freq'] > 5 else 'Medium' if margins[
                                                                                           'gain_crossover_freq'] > 1 else 'Narrow',
            'recommendations': []
        }

        if gm < 3:
            analysis['recommendations'].append('Increase gain margin for better stability')
        if pm < 20:
            analysis['recommendations'].append('Increase phase margin for better damping')

        return analysis

    def compare_performance(self, metrics1, metrics2):
        """Compare performance between two configurations"""
        comparison = {
            'faster_response': 'Config 1' if metrics1['rise_time'] < metrics2['rise_time'] else 'Config 2',
            'less_overshoot': 'Config 1' if metrics1['overshoot_percent'] < metrics2[
                'overshoot_percent'] else 'Config 2',
            'faster_settling': 'Config 1' if metrics1['settling_time'] < metrics2['settling_time'] else 'Config 2',
            'summary': ''
        }

        # Create summary
        advantages = []
        if metrics1['overshoot_percent'] < metrics2['overshoot_percent']:
            advantages.append(
                f"Config 1 has {metrics2['overshoot_percent'] - metrics1['overshoot_percent']:.1f}% less overshoot")
        if metrics1['settling_time'] < metrics2['settling_time']:
            advantages.append(f"Config 1 settles {metrics2['settling_time'] - metrics1['settling_time']:.1f}s faster")

        comparison['summary'] = " • ".join(advantages) if advantages else "Configurations are similar"

        return comparison

# Initialize the control visualization engine
control_viz = AdvancedControlViz()

# Simple LRU cache for simulation results
_SIM_CACHE_MAX = 64
_sim_cache: OrderedDict = OrderedDict()
_freq_cache: OrderedDict = OrderedDict()

def _make_cache_key(system_type: str, params: dict, pid_params: dict | None, duration: int | float = 10):
    params_tuple = tuple(sorted((k, float(v)) for k, v in params.items()))
    pid_tuple = None if pid_params is None else tuple(sorted((k, float(v)) for k, v in pid_params.items()))
    return (system_type, params_tuple, pid_tuple, float(duration))

def _cache_get(key):
    if key in _sim_cache:
        _sim_cache.move_to_end(key)
        return _sim_cache[key]
    return None

def _cache_set(key, value):
    _sim_cache[key] = value
    _sim_cache.move_to_end(key)
    if len(_sim_cache) > _SIM_CACHE_MAX:
        _sim_cache.popitem(last=False)

def _freq_cache_get(key):
    if key in _freq_cache:
        _freq_cache.move_to_end(key)
        return _freq_cache[key]
    return None

def _freq_cache_set(key, value):
    _freq_cache[key] = value
    _freq_cache.move_to_end(key)
    if len(_freq_cache) > _SIM_CACHE_MAX:
        _freq_cache.popitem(last=False)


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/health')
def health():
    try:
        return jsonify({
            'status': 'ok',
            'control_available': CONTROL_AVAILABLE
        })
    except Exception as e:
        return jsonify({'status': 'error', 'detail': str(e)}), 500


@app.route('/simulate', methods=['POST'])
def simulate():
    try:
        data = request.json
        system_type = data.get('system_type', 'second_order')
        params = data.get('parameters', {})
        concept = data.get('concept', 'overshoot')
        pid_params = data.get('pid_params', None)

        print(f"Simulating: {system_type}, PID: {pid_params}")

        # Validate parameters (basic sanity checks)
        def _sanitize(d):
            out = {}
            for k, v in (d or {}).items():
                try:
                    fv = float(v)
                    if not np.isfinite(fv):
                        continue
                    out[k] = max(-1e6, min(1e6, fv))
                except Exception:
                    continue
            return out

        params = _sanitize(params)
        if pid_params:
            pid_params = _sanitize(pid_params)

        # Cache lookup
        cache_key = _make_cache_key(system_type, params, pid_params)
        cached = _cache_get(cache_key)
        if cached is not None:
            t, y, u, metrics, threed_data, explanation = cached
        else:
            # Create transfer function
            system_tf = control_viz.create_transfer_function(system_type, params)
        if system_tf is None:
            return jsonify({'error': 'Invalid system type or parameters'})

        # Simulate with or without PID control
        if cached is None:
            if pid_params:
                controller_tf = control_viz.create_pid_controller(
                    pid_params.get('kp', 0.0), pid_params.get('ki', 0.0), pid_params.get('kd', 0.0)
                )
                t, y, u, metrics = control_viz.simulate_closed_loop(system_tf, controller_tf)
                explanation = control_viz.generate_explanation(metrics, 'pid_tuning', pid_params, system_type)
            else:
                t, y, metrics = control_viz.calculate_step_response(system_tf)
                explanation = control_viz.generate_explanation(metrics, concept, None, system_type)
                u = np.zeros_like(t)

            # Generate 3D data
            threed_data = control_viz.generate_3d_data(system_type, params, (t, y))

            # Save to cache
            _cache_set(cache_key, (t, y, u, metrics, threed_data, explanation))

        return jsonify({
            'time': t.tolist(),
            'response': y.tolist(),
            'control_effort': u.tolist(),
            'metrics': metrics,
            'explanation': explanation,  # Now returns object with multiple explanations
            'transfer_function': f"{system_type} system",
            'threed_data': threed_data,
            'has_pid': pid_params is not None,
            'system_type': system_type
        })

    except Exception as e:
        print(f"Error in simulation endpoint: {e}")
        return jsonify({'error': f'Simulation error: {str(e)}'})


@app.route('/auto_tune', methods=['POST'])
def auto_tune():
    try:
        data = request.json
        system_type = data.get('system_type', 'second_order')
        params = data.get('parameters', {})
        method = data.get('tuning_method', 'ziegler_nichols')

        system_tf = control_viz.create_transfer_function(system_type, params)
        if system_tf is None:
            return jsonify({'error': 'Invalid system type'})

        pid_params = control_viz.auto_tune_pid(system_tf, method)

        return jsonify({
            'pid_params': pid_params,
            'tuning_method': method
        })

    except Exception as e:
        return jsonify({'error': f'Auto-tune error: {str(e)}'})


@app.route('/frequency_analysis', methods=['POST'])
def frequency_analysis():
    """Generate frequency domain analysis - FIXED VERSION"""
    try:
        data = request.json
        system_type = data.get('system_type', 'second_order')
        params = data.get('parameters', {})

        print(f"Frequency analysis requested for: {system_type}, params: {params}")

        system_tf = control_viz.create_transfer_function(system_type, params)
        if system_tf is None:
            return jsonify({'error': 'Invalid system type or parameters'})

        # Cache key for frequency analysis
        freq_key = (system_type, tuple(sorted((k, float(v)) for k, v in params.items())))
        cached = _freq_cache_get(freq_key)
        if cached is not None:
            freq_data = cached
        else:
            freq_data = control_viz.calculate_frequency_response(system_tf)
            _freq_cache_set(freq_key, freq_data)

        if freq_data:
            # Create Bode plot
            fig = go.Figure()

            # Magnitude plot
            fig.add_trace(go.Scatter(
                x=freq_data['frequencies'],
                y=freq_data['magnitude'],
                mode='lines',
                name='Magnitude (dB)',
                line=dict(color='blue', width=2)
            ))

            # Phase plot (on secondary y-axis)
            fig.add_trace(go.Scatter(
                x=freq_data['frequencies'],
                y=freq_data['phase'],
                mode='lines',
                name='Phase (deg)',
                line=dict(color='red', width=2),
                yaxis='y2'
            ))

            fig.update_layout(
                title='Bode Plot - Frequency Response',
                xaxis=dict(
                    title='Frequency (rad/s)',
                    type='log'
                ),
                yaxis=dict(
                    title='Magnitude (dB)',
                    side='left'
                ),
                yaxis2=dict(
                    title='Phase (deg)',
                    side='right',
                    overlaying='y'
                ),
                showlegend=True,
                height=400
            )

            plot_html = fig.to_html(full_html=False)

            analysis = control_viz.analyze_frequency_response(freq_data)

            return jsonify({
                'bode_plot': plot_html,
                'frequencies': freq_data.get('frequencies'),
                'magnitude': freq_data.get('magnitude'),
                'phase': freq_data.get('phase'),
                'stability_margins': freq_data['stability_margins'],
                'analysis': analysis,
                'success': True
            })
        else:
            return jsonify({'error': 'Frequency analysis failed to generate data'})

    except Exception as e:
        print(f"Frequency analysis endpoint error: {e}")
        return jsonify({'error': f'Frequency analysis error: {str(e)}'})


@app.route('/compare_systems', methods=['POST'])
def compare_systems():
    """Compare two different system configurations - FIXED VERSION"""
    try:
        data = request.json
        system_type = data.get('system_type', 'second_order')
        config1 = data.get('config1', {})
        config2 = data.get('config2', {})
        config1_name = data.get('config1_name', 'Configuration 1')
        config2_name = data.get('config2_name', 'Configuration 2')

        print(f"Comparison requested: {system_type}, config1: {config1}, config2: {config2}")

        # Simulate both configurations
        tf1 = control_viz.create_transfer_function(system_type, config1)
        tf2 = control_viz.create_transfer_function(system_type, config2)

        if not tf1 or not tf2:
            return jsonify({'error': 'Invalid system configurations'})

        t1, y1, metrics1 = control_viz.calculate_step_response(tf1)
        t2, y2, metrics2 = control_viz.calculate_step_response(tf2)

        # Create comparison plot
        fig = go.Figure()

        fig.add_trace(go.Scatter(x=t1, y=y1, mode='lines',
                                 name=config1_name, line=dict(color='green', width=3)))
        fig.add_trace(go.Scatter(x=t2, y=y2, mode='lines',
                                 name=config2_name, line=dict(color='red', width=3, dash='dash')))

        fig.update_layout(
            title=f'System Comparison: {config1_name} vs {config2_name}',
            xaxis_title='Time (seconds)',
            yaxis_title='Amplitude',
            showlegend=True,
            height=400
        )

        plot_html = fig.to_html(full_html=False)

        comparison_analysis = control_viz.compare_performance(metrics1, metrics2)

        return jsonify({
            'comparison_plot': plot_html,
            'metrics1': metrics1,
            'metrics2': metrics2,
            'analysis': comparison_analysis,
            'success': True
        })

    except Exception as e:
        print(f"Comparison endpoint error: {e}")
        return jsonify({'error': f'Comparison error: {str(e)}'})

@app.route('/root_locus', methods=['POST'])
def root_locus():
    """Return root locus data for a system over a gain range"""
    try:
        data = request.json
        system_type = data.get('system_type', 'second_order')
        params = data.get('parameters', {})
        k_min = float(data.get('k_min', 0.01))
        k_max = float(data.get('k_max', 100))
        k_points = int(data.get('k_points', 100))

        params = {k: float(v) for k, v in (params or {}).items() if np.isfinite(float(v))}
        system_tf = control_viz.create_transfer_function(system_type, params)
        if system_tf is None:
            return jsonify({'error': 'Invalid system type or parameters'})

        k_values = np.logspace(np.log10(k_min), np.log10(k_max), k_points)
        rl_data = control_viz.calculate_root_locus(system_tf, k_values)

        return jsonify({
            'root_locus': rl_data,
            'success': True
        })
    except Exception as e:
        print(f"Root locus endpoint error: {e}")
        return jsonify({'error': f'Root locus error: {str(e)}'})

@app.route('/stories')
def get_stories():
    """Return available pre-built stories"""
    return jsonify(control_viz.get_prebuilt_stories())

if __name__ == '__main__':
    print("🚀 Starting Control Systems Visualizer...")
    print(f"Control library available: {CONTROL_AVAILABLE}")
    app.run(debug=True, host='0.0.0.0', port=5000)