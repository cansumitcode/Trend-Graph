/**
 * 2-Link Robot Arm Control Simulation
 *
 * This simulation models a 2-link planar robot arm with PID control.
 * Each joint has dynamics G(s) = 1 / (s^2 + 2s)
 *
 * Features:
 * - Real-time physics simulation using Runge-Kutta 4th order method
 * - PID control for each joint
 * - Control system analysis (Bode plots, gain/phase margins, step response)
 * - Interactive 2D visualization
 */

// ============================================
// GLOBAL VARIABLES AND CONFIGURATION
// ============================================

// Robot arm parameters
const LINK1_LENGTH = 1.0;  // Length of first link (meters)
const LINK2_LENGTH = 1.0;  // Length of second link (meters)

// Simulation parameters
const DT = 0.01;           // Time step (seconds)
const MAX_TIME = 20;       // Maximum time history to display (seconds)
const HISTORY_SIZE = Math.ceil(MAX_TIME / DT);

// PID parameters for each joint
let pid1 = { kp: 10, ki: 0, kd: 2 };
let pid2 = { kp: 10, ki: 0, kd: 2 };

// Target end-effector position
let targetX = 1.5;
let targetY = 1.5;

// State variables for each joint
// state = [position, velocity] for each joint
let state1 = [0, 0];       // Joint 1: [angle, angular_velocity]
let state2 = [0, 0];       // Joint 2: [angle, angular_velocity]

// PID integral and previous error terms
let integral1 = 0, prevError1 = 0;
let integral2 = 0, prevError2 = 0;

// Data history for plotting
let timeHistory = [];
let angle1History = [];
let angle2History = [];
let error1History = [];
let error2History = [];
let target1History = [];
let target2History = [];

// Canvas context
let canvas, ctx;

// Animation control
let animationId = null;
let simulationTime = 0;

// Animation smoothing
let prevTheta1 = 0;
let prevTheta2 = 0;
let smoothedTheta1 = 0;
let smoothedTheta2 = 0;
const SMOOTHING_FACTOR = 0.15;

// Visual effects
let trailPositions = [];
const MAX_TRAIL_LENGTH = 30;
let particles = [];

// Joint glow effects
let jointGlowIntensity = 0;
let targetPulsePhase = 0;

// Hand tracking variables
let hands = null;
let camera = null;
let isHandTrackingActive = false;
let handVideoElement = null;
let handCanvasElement = null;
let handCanvasCtx = null;
let handDetected = false;

// ============================================
// INVERSE KINEMATICS
// ============================================

/**
 * Calculate inverse kinematics for 2-link planar arm
 * Returns the two possible solutions (elbow up/down)
 * Uses the geometric solution for 2-link arm
 */
function inverseKinematics(x, y) {
    // Distance from base to target
    const r = Math.sqrt(x * x + y * y);

    // Check if target is reachable
    const maxReach = LINK1_LENGTH + LINK2_LENGTH;
    const minReach = Math.abs(LINK1_LENGTH - LINK2_LENGTH);

    if (r > maxReach || r < minReach) {
        // Target unreachable, return closest solution
        const angle = Math.atan2(y, x);
        return {
            theta1: angle,
            theta2: 0,
            reachable: false
        };
    }

    // Using law of cosines to find angles
    // cos(theta2) = (r^2 - L1^2 - L2^2) / (2 * L1 * L2)
    const cosTheta2 = (r * r - LINK1_LENGTH * LINK2_LENGTH - LINK2_LENGTH * LINK2_LENGTH)
                      / (2 * LINK1_LENGTH * LINK2_LENGTH);

    // Elbow-down solution (default)
    const theta2 = Math.acos(Math.max(-1, Math.min(1, cosTheta2)));

    // Calculate theta1 using atan2
    const alpha = Math.atan2(y, x);
    const beta = Math.atan2(LINK2_LENGTH * Math.sin(theta2),
                            LINK1_LENGTH + LINK2_LENGTH * Math.cos(theta2));
    const theta1 = alpha - beta;

    return {
        theta1: theta1,
        theta2: theta2,
        reachable: true
    };
}

/**
 * Forward kinematics: calculate end-effector position from joint angles
 */
function forwardKinematics(theta1, theta2) {
    const x = LINK1_LENGTH * Math.cos(theta1) + LINK2_LENGTH * Math.cos(theta1 + theta2);
    const y = LINK1_LENGTH * Math.sin(theta1) + LINK2_LENGTH * Math.sin(theta1 + theta2);
    return { x, y };
}

// ============================================
// PID CONTROLLER
// ============================================

/**
 * PID Controller implementation
 * Computes control output based on error and PID gains
 *
 * u(t) = Kp * e(t) + Ki * ∫e(t)dt + Kd * de(t)/dt
 */
function pidController(error, prevError, integral, dt, kp, ki, kd) {
    // Proportional term
    const P = kp * error;

    // Integral term (with anti-windup limiting)
    integral += error * dt;
    integral = Math.max(-10, Math.min(10, integral)); // Anti-windup
    const I = ki * integral;

    // Derivative term (on measurement, not error, for smoother response)
    const derivative = (error - prevError) / dt;
    const D = kd * derivative;

    // Total control output
    const output = P + I + D;

    return { output, integral, derivative };
}

// ============================================
// SYSTEM DYNAMICS
// ============================================

/**
 * Plant dynamics: G(s) = 1 / (s^2 + 2s)
 * This is a second-order system with damping
 *
 * State-space representation:
 * x1 = position (angle)
 * x2 = velocity (angular velocity)
 * dx1/dt = x2
 * dx2/dt = -2*x2 + u (control input)
 */
function systemDynamics(state, controlInput) {
    const [position, velocity] = state;

    // dx1/dt = x2
    const dPosition = velocity;

    // dx2/dt = -2*x2 + u
    // The -2*x2 term provides natural damping
    const dVelocity = -2 * velocity + controlInput;

    return [dPosition, dVelocity];
}

/**
 * Runge-Kutta 4th order integration
 * More accurate than Euler for numerical simulation
 */
function rk4Step(state, controlInput, dt) {
    const k1 = systemDynamics(state, controlInput);
    const k2 = systemDynamics([
        state[0] + 0.5 * dt * k1[0],
        state[1] + 0.5 * dt * k1[1]
    ], controlInput);
    const k3 = systemDynamics([
        state[0] + 0.5 * dt * k2[0],
        state[1] + 0.5 * dt * k2[1]
    ], controlInput);
    const k4 = systemDynamics([
        state[0] + dt * k3[0],
        state[1] + dt * k3[1]
    ], controlInput);

    return [
        state[0] + (dt / 6) * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]),
        state[1] + (dt / 6) * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
    ];
}

// ============================================
// CONTROL SYSTEM ANALYSIS
// ============================================

/**
 * Compute frequency response of open-loop system
 * L(s) = C(s) * G(s) = (Kp + Ki/s + Kd*s) * 1/(s^2 + 2s)
 */
function computeFrequencyResponse(kp, ki, kd, frequencies) {
    const magnitude = [];
    const phase = [];

    for (let w of frequencies) {
        // Complex frequency s = jw
        // G(jw) = 1 / ((jw)^2 + 2(jw)) = 1 / (-w^2 + 2jw)
        const Gw_real = -w * w / (w * w * w * w + 4 * w * w);
        const Gw_imag = -2 * w / (w * w * w * w + 4 * w * w);

        // C(jw) = Kp + Ki/(jw) + Kd*(jw)
        // = Kp + Kd*jw - Ki*j/w
        // = Kp + j*(Kd*w - Ki/w)
        const Cw_real = kp;
        const Cw_imag = kd * w - ki / w;

        // L(jw) = C(jw) * G(jw)
        const Lw_real = Cw_real * Gw_real - Cw_imag * Gw_imag;
        const Lw_imag = Cw_real * Gw_imag + Cw_imag * Gw_real;

        // Magnitude in dB
        const mag = Math.sqrt(Lw_real * Lw_real + Lw_imag * Lw_imag);
        const mag_dB = 20 * Math.log10(mag + 1e-10);
        magnitude.push(mag_dB);

        // Phase in degrees
        const ph = Math.atan2(Lw_imag, Lw_real) * 180 / Math.PI;
        phase.push(ph);
    }

    return { magnitude, phase };
}

/**
 * Compute gain and phase margins
 * These indicate relative stability of the closed-loop system
 */
function computeMargins(kp, ki, kd) {
    const frequencies = [];
    for (let i = -2; i <= 3; i += 0.01) {
        frequencies.push(Math.pow(10, i));
    }

    const { magnitude, phase } = computeFrequencyResponse(kp, ki, kd, frequencies);

    // Find phase crossover frequency (where magnitude = 0 dB)
    let gainMargin = Infinity;
    let phaseMargin = Infinity;

    // Find gain crossover (where magnitude crosses 0 dB)
    let gainCrossoverFreq = null;
    for (let i = 0; i < frequencies.length - 1; i++) {
        if (magnitude[i] > 0 && magnitude[i + 1] < 0) {
            gainCrossoverFreq = frequencies[i];
            phaseMargin = phase[i] + 180;
            break;
        }
    }

    // Find phase crossover (where phase crosses -180)
    for (let i = 0; i < frequencies.length - 1; i++) {
        if (phase[i] > -180 && phase[i + 1] < -180) {
            gainMargin = -magnitude[i];
            break;
        }
    }

    // Check stability: system is stable if phase margin > 0 and gain margin > 0
    const isStable = phaseMargin > 0 && gainMargin > 0;

    return {
        gainMargin: gainMargin === Infinity ? '∞' : gainMargin.toFixed(2),
        phaseMargin: phaseMargin === Infinity ? '∞' : phaseMargin.toFixed(2),
        isStable
    };
}

/**
 * Compute step response of closed-loop system
 * Uses numerical simulation
 */
function computeStepResponse(kp, ki, kd, duration = 5, dt = 0.01) {
    const t = [];
    const y = [];

    let state = [0, 0];  // Initial state: position=0, velocity=0
    let integral = 0;
    let prevError = 0;

    const setpoint = 1.0; // Unit step

    for (let time = 0; time <= duration; time += dt) {
        t.push(time);
        y.push(state[0]);

        const error = setpoint - state[0];
        const pid = pidController(error, prevError, integral, dt, kp, ki, kd);

        state = rk4Step(state, pid.output, dt);
        integral = pid.integral;
        prevError = error;
    }

    return { t, y };
}

// ============================================
// PLOTTING FUNCTIONS
// ============================================

/**
 * Update Bode plot using Plotly
 */
function updateBodePlot() {
    const frequencies = [];
    for (let i = -2; i <= 3; i += 0.02) {
        frequencies.push(Math.pow(10, i));
    }

    const { magnitude, phase } = computeFrequencyResponse(pid1.kp, pid1.ki, pid1.kd, frequencies);

    const magnitudeTrace = {
        x: frequencies.map(f => f / (2 * Math.PI)), // Convert to Hz
        y: magnitude,
        type: 'scatter',
        mode: 'lines',
        name: 'Magnitude',
        line: { color: '#00d4ff', width: 2 },
        xaxis: 'x1',
        yaxis: 'y1'
    };

    const phaseTrace = {
        x: frequencies.map(f => f / (2 * Math.PI)),
        y: phase,
        type: 'scatter',
        mode: 'lines',
        name: 'Phase',
        line: { color: '#ff4444', width: 2 },
        xaxis: 'x2',
        yaxis: 'y2'
    };

    const layout = {
        grid: { rows: 2, columns: 1, pattern: 'independent' },
        xaxis: { type: 'log', title: 'Frequency (Hz)', domain: [0, 1] },
        yaxis: { title: 'Magnitude (dB)', anchor: 'x1' },
        xaxis2: { type: 'log', title: 'Frequency (Hz)', anchor: 'y2' },
        yaxis2: { title: 'Phase (deg)', anchor: 'x2' },
        paper_bgcolor: 'rgba(0,0,0,0)',
        plot_bgcolor: 'rgba(0,0,0,0.2)',
        font: { color: '#e0e0e0' },
        margin: { l: 50, r: 30, t: 30, b: 50 }
    };

    Plotly.newPlot('bode-plot', [magnitudeTrace, phaseTrace], layout, {responsive: true});
}

/**
 * Update step response plot
 */
function updateStepPlot() {
    const { t, y } = computeStepResponse(pid1.kp, pid1.ki, pid1.kd);

    const trace = {
        x: t,
        y: y,
        type: 'scatter',
        mode: 'lines',
        line: { color: '#00d4ff', width: 2 },
        fill: 'tozeroy',
        fillcolor: 'rgba(0, 212, 255, 0.1)'
    };

    const layout = {
        xaxis: { title: 'Time (s)', gridcolor: 'rgba(255,255,255,0.1)' },
        yaxis: { title: 'Response', gridcolor: 'rgba(255,255,255,0.1)', range: [0, 1.5] },
        paper_bgcolor: 'rgba(0,0,0,0)',
        plot_bgcolor: 'rgba(0,0,0,0.2)',
        font: { color: '#e0e0e0' },
        margin: { l: 50, r: 30, t: 30, b: 50 }
    };

    Plotly.newPlot('step-plot', [trace], layout, {responsive: true});
}

/**
 * Update angle and error plots
 */
function updateTimePlots() {
    // Joint angles plot
    const angle1Trace = {
        x: timeHistory,
        y: angle1History,
        type: 'scatter',
        mode: 'lines',
        name: 'Joint 1 Actual',
        line: { color: '#00d4ff', width: 2 }
    };

    const target1Trace = {
        x: timeHistory,
        y: target1History,
        type: 'scatter',
        mode: 'lines',
        name: 'Joint 1 Target',
        line: { color: '#00d4ff', width: 2, dash: 'dash' }
    };

    const angle2Trace = {
        x: timeHistory,
        y: angle2History,
        type: 'scatter',
        mode: 'lines',
        name: 'Joint 2 Actual',
        line: { color: '#ff4444', width: 2 }
    };

    const target2Trace = {
        x: timeHistory,
        y: target2History,
        type: 'scatter',
        mode: 'lines',
        name: 'Joint 2 Target',
        line: { color: '#ff4444', width: 2, dash: 'dash' }
    };

    const anglesLayout = {
        xaxis: { title: 'Time (s)', gridcolor: 'rgba(255,255,255,0.1)' },
        yaxis: { title: 'Angle (rad)', gridcolor: 'rgba(255,255,255,0.1)' },
        paper_bgcolor: 'rgba(0,0,0,0)',
        plot_bgcolor: 'rgba(0,0,0,0.2)',
        font: { color: '#e0e0e0' },
        legend: { x: 0, y: 1.1, orientation: 'h' },
        margin: { l: 50, r: 30, t: 60, b: 50 }
    };

    Plotly.newPlot('angles-plot', [angle1Trace, target1Trace, angle2Trace, target2Trace],
                   anglesLayout, {responsive: true});

    // Error plot
    const error1Trace = {
        x: timeHistory,
        y: error1History,
        type: 'scatter',
        mode: 'lines',
        name: 'Joint 1 Error',
        line: { color: '#00d4ff', width: 2 }
    };

    const error2Trace = {
        x: timeHistory,
        y: error2History,
        type: 'scatter',
        mode: 'lines',
        name: 'Joint 2 Error',
        line: { color: '#ff4444', width: 2 }
    };

    const errorLayout = {
        xaxis: { title: 'Time (s)', gridcolor: 'rgba(255,255,255,0.1)' },
        yaxis: { title: 'Error (rad)', gridcolor: 'rgba(255,255,255,0.1)' },
        paper_bgcolor: 'rgba(0,0,0,0)',
        plot_bgcolor: 'rgba(0,0,0,0.2)',
        font: { color: '#e0e0e0' },
        legend: { x: 0, y: 1.1, orientation: 'h' },
        margin: { l: 50, r: 30, t: 60, b: 50 }
    };

    Plotly.newPlot('error-plot', [error1Trace, error2Trace], errorLayout, {responsive: true});
}

// ============================================
// CANVAS VISUALIZATION
// ============================================

/**
 * Initialize the canvas
 */
function initCanvas() {
    canvas = document.getElementById('robot-canvas');
    ctx = canvas.getContext('2d');
}

/**
 * Draw the robot arm on canvas with enhanced animations
 */
function drawRobot(theta1, theta2, targetX, targetY) {
    // Apply smoothing interpolation for fluid motion
    smoothedTheta1 = smoothedTheta1 + (theta1 - smoothedTheta1) * SMOOTHING_FACTOR;
    smoothedTheta2 = smoothedTheta2 + (theta2 - smoothedTheta2) * SMOOTHING_FACTOR;

    // Use smoothed angles for rendering
    const renderTheta1 = smoothedTheta1;
    const renderTheta2 = smoothedTheta2;

    // Coordinate transformation
    const scale = 80;
    const offsetX = canvas.width / 2;
    const offsetY = canvas.height / 2 + 50;

    // Calculate joint positions
    const joint1X = offsetX;
    const joint1Y = offsetY;

    const joint2X = joint1X + LINK1_LENGTH * scale * Math.cos(renderTheta1);
    const joint2Y = joint1Y - LINK1_LENGTH * scale * Math.sin(renderTheta1);

    const endX = joint2X + LINK2_LENGTH * scale * Math.cos(renderTheta1 + renderTheta2);
    const endY = joint2Y - LINK2_LENGTH * scale * Math.sin(renderTheta1 + renderTheta2);

    // Draw animated background gradient
    drawAnimatedBackground();

    // Draw coordinate grid with animation
    drawAnimatedGrid(offsetX, offsetY, scale);

    // Draw reachable area with glow
    drawReachableArea(offsetX, offsetY, scale);

    // Draw motion trail
    updateAndDrawTrail(endX, endY);

    // Draw shadow links (for depth effect)
    drawShadowLinks(joint1X, joint1Y, joint2X, joint2Y, endX, endY);

    // Draw Link 1 with gradient and glow
    drawLink1(joint1X, joint1Y, joint2X, joint2Y, renderTheta1);

    // Draw Link 2 with gradient and glow
    drawLink2(joint2X, joint2Y, endX, endY, renderTheta1, renderTheta2);

    // Draw animated joints
    drawAnimatedJoints(joint1X, joint1Y, joint2X, joint2Y, endX, endY);

    // Draw target with pulse animation
    drawAnimatedTarget(offsetX, offsetY, targetX, targetY, scale);

    // Draw particles
    updateAndDrawParticles();

    // Draw labels
    drawLabels(joint1X, joint1Y, offsetX, offsetY, targetX, targetY, scale);
}

/**
 * Draw animated gradient background
 */
function drawAnimatedBackground() {
    const gradient = ctx.createRadialGradient(
        canvas.width / 2, canvas.height / 2, 0,
        canvas.width / 2, canvas.height / 2, canvas.width / 2
    );
    gradient.addColorStop(0, '#1a1a3a');
    gradient.addColorStop(0.5, '#0a0a1a');
    gradient.addColorStop(1, '#050510');
    ctx.fillStyle = gradient;
    ctx.fillRect(0, 0, canvas.width, canvas.height);
}

/**
 * Draw animated coordinate grid
 */
function drawAnimatedGrid(offsetX, offsetY, scale) {
    const time = Date.now() / 1000;
    const alpha = 0.08 + Math.sin(time * 2) * 0.03;

    ctx.strokeStyle = `rgba(0, 212, 255, ${alpha})`;
    ctx.lineWidth = 1;
    ctx.shadowBlur = 0;

    // Horizontal grid lines
    for (let i = -2; i <= 2; i += 0.5) {
        const y = offsetY - i * scale;
        ctx.beginPath();
        ctx.moveTo(0, y);
        ctx.lineTo(canvas.width, y);
        ctx.stroke();
    }

    // Vertical grid lines
    for (let i = -2; i <= 2; i += 0.5) {
        const x = offsetX + i * scale;
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.lineTo(x, canvas.height);
        ctx.stroke();
    }

    // Draw axes with glow
    ctx.strokeStyle = 'rgba(0, 212, 255, 0.3)';
    ctx.lineWidth = 2;
    ctx.shadowColor = '#00d4ff';
    ctx.shadowBlur = 10;

    // X axis
    ctx.beginPath();
    ctx.moveTo(0, offsetY);
    ctx.lineTo(canvas.width, offsetY);
    ctx.stroke();

    // Y axis
    ctx.beginPath();
    ctx.moveTo(offsetX, 0);
    ctx.lineTo(offsetX, canvas.height);
    ctx.stroke();

    ctx.shadowBlur = 0;
}

/**
 * Draw reachable area with animated glow
 */
function drawReachableArea(offsetX, offsetY, scale) {
    const time = Date.now() / 1000;
    const glowIntensity = 0.15 + Math.sin(time * 3) * 0.05;

    const maxReach = (LINK1_LENGTH + LINK2_LENGTH) * scale;

    // Outer glow
    const gradient = ctx.createRadialGradient(offsetX, offsetY, maxReach * 0.8, offsetX, offsetY, maxReach);
    gradient.addColorStop(0, 'rgba(0, 212, 255, 0)');
    gradient.addColorStop(1, `rgba(0, 212, 255, ${glowIntensity})`);

    ctx.fillStyle = gradient;
    ctx.beginPath();
    ctx.arc(offsetX, offsetY, maxReach, 0, 2 * Math.PI);
    ctx.fill();

    // Dashed boundary line
    ctx.strokeStyle = 'rgba(0, 212, 255, 0.4)';
    ctx.lineWidth = 2;
    ctx.setLineDash([8, 8]);
    ctx.lineDashOffset = -time * 20;
    ctx.beginPath();
    ctx.arc(offsetX, offsetY, maxReach, 0, 2 * Math.PI);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.lineDashOffset = 0;
}

/**
 * Update and draw motion trail
 */
function updateAndDrawTrail(endX, endY) {
    // Add current position to trail
    trailPositions.push({ x: endX, y: endY, time: Date.now() });

    // Remove old positions
    const now = Date.now();
    trailPositions = trailPositions.filter(pos => now - pos.time < 1000);
    if (trailPositions.length > MAX_TRAIL_LENGTH) {
        trailPositions.shift();
    }

    // Draw trail
    if (trailPositions.length > 1) {
        for (let i = 1; i < trailPositions.length; i++) {
            const pos = trailPositions[i];
            const prevPos = trailPositions[i - 1];
            const age = (now - pos.time) / 1000;
            const alpha = (1 - age) * 0.5;
            const width = (1 - age) * 8;

            ctx.strokeStyle = `rgba(255, 100, 100, ${alpha})`;
            ctx.lineWidth = width;
            ctx.lineCap = 'round';
            ctx.beginPath();
            ctx.moveTo(prevPos.x, prevPos.y);
            ctx.lineTo(pos.x, pos.y);
            ctx.stroke();
        }
    }
}

/**
 * Draw shadow links for depth effect
 */
function drawShadowLinks(joint1X, joint1Y, joint2X, joint2Y, endX, endY) {
    const shadowOffset = 8;
    ctx.shadowColor = 'rgba(0, 0, 0, 0.5)';
    ctx.shadowBlur = 15;
    ctx.shadowOffsetX = shadowOffset;
    ctx.shadowOffsetY = shadowOffset;

    // Link 1 shadow
    ctx.strokeStyle = 'rgba(0, 0, 0, 0.3)';
    ctx.lineWidth = 12;
    ctx.beginPath();
    ctx.moveTo(joint1X, joint1Y);
    ctx.lineTo(joint2X, joint2Y);
    ctx.stroke();

    // Link 2 shadow
    ctx.lineWidth = 10;
    ctx.beginPath();
    ctx.moveTo(joint2X, joint2Y);
    ctx.lineTo(endX, endY);
    ctx.stroke();

    ctx.shadowBlur = 0;
    ctx.shadowOffsetX = 0;
    ctx.shadowOffsetY = 0;
}

/**
 * Draw Link 1 with gradient and glow
 */
function drawLink1(joint1X, joint1Y, joint2X, joint2Y, theta1) {
    // Create gradient along the link
    const gradient = ctx.createLinearGradient(joint1X, joint1Y, joint2X, joint2Y);
    gradient.addColorStop(0, '#0099cc');
    gradient.addColorStop(0.5, '#00d4ff');
    gradient.addColorStop(1, '#00ffff');

    // Glow effect
    ctx.shadowColor = '#00d4ff';
    ctx.shadowBlur = 20;

    // Main link
    ctx.strokeStyle = gradient;
    ctx.lineWidth = 14;
    ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.moveTo(joint1X, joint1Y);
    ctx.lineTo(joint2X, joint2Y);
    ctx.stroke();

    // Inner highlight
    ctx.shadowBlur = 0;
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.3)';
    ctx.lineWidth = 6;
    ctx.beginPath();
    ctx.moveTo(joint1X, joint1Y);
    ctx.lineTo(joint2X, joint2Y);
    ctx.stroke();
}

/**
 * Draw Link 2 with gradient and glow
 */
function drawLink2(joint2X, joint2Y, endX, endY, theta1, theta2) {
    // Create gradient
    const gradient = ctx.createLinearGradient(joint2X, joint2Y, endX, endY);
    gradient.addColorStop(0, '#cc3333');
    gradient.addColorStop(0.5, '#ff4444');
    gradient.addColorStop(1, '#ff6666');

    // Glow effect
    ctx.shadowColor = '#ff4444';
    ctx.shadowBlur = 15;

    // Main link
    ctx.strokeStyle = gradient;
    ctx.lineWidth = 12;
    ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.moveTo(joint2X, joint2Y);
    ctx.lineTo(endX, endY);
    ctx.stroke();

    // Inner highlight
    ctx.shadowBlur = 0;
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.3)';
    ctx.lineWidth = 5;
    ctx.beginPath();
    ctx.moveTo(joint2X, joint2Y);
    ctx.lineTo(endX, endY);
    ctx.stroke();
}

/**
 * Draw animated joints
 */
function drawAnimatedJoints(joint1X, joint1Y, joint2X, joint2Y, endX, endY) {
    const time = Date.now() / 1000;

    // Base joint - pulsing glow
    const basePulse = 1 + Math.sin(time * 4) * 0.1;
    ctx.shadowColor = '#ffffff';
    ctx.shadowBlur = 20 * basePulse;

    // Outer glow
    ctx.fillStyle = 'rgba(255, 255, 255, 0.3)';
    ctx.beginPath();
    ctx.arc(joint1X, joint1Y, 12 * basePulse, 0, 2 * Math.PI);
    ctx.fill();

    // Inner joint
    const baseGradient = ctx.createRadialGradient(
        joint1X - 3, joint1Y - 3, 0,
        joint1X, joint1Y, 8
    );
    baseGradient.addColorStop(0, '#ffffff');
    baseGradient.addColorStop(0.5, '#00d4ff');
    baseGradient.addColorStop(1, '#0099cc');

    ctx.fillStyle = baseGradient;
    ctx.beginPath();
    ctx.arc(joint1X, joint1Y, 8, 0, 2 * Math.PI);
    ctx.fill();

    // Middle joint
    const midPulse = 1 + Math.sin(time * 4 + 1) * 0.08;
    ctx.shadowColor = '#ffff00';
    ctx.shadowBlur = 15 * midPulse;

    const midGradient = ctx.createRadialGradient(
        joint2X - 2, joint2Y - 2, 0,
        joint2X, joint2Y, 7
    );
    midGradient.addColorStop(0, '#ffffaa');
    midGradient.addColorStop(0.5, '#ffff00');
    midGradient.addColorStop(1, '#cc9900');

    ctx.fillStyle = midGradient;
    ctx.beginPath();
    ctx.arc(joint2X, joint2Y, 6 * midPulse, 0, 2 * Math.PI);
    ctx.fill();

    // End effector with particle emission
    ctx.shadowColor = '#ff4444';
    ctx.shadowBlur = 15;

    const endGradient = ctx.createRadialGradient(
        endX - 2, endY - 2, 0,
        endX, endY, 6
    );
    endGradient.addColorStop(0, '#ffaaaa');
    endGradient.addColorStop(0.5, '#ff4444');
    endGradient.addColorStop(1, '#cc2222');

    ctx.fillStyle = endGradient;
    ctx.beginPath();
    ctx.arc(endX, endY, 5, 0, 2 * Math.PI);
    ctx.fill();

    // Emit particles from end effector
    if (Math.random() < 0.3) {
        emitParticle(endX, endY);
    }

    ctx.shadowBlur = 0;
}

/**
 * Emit a particle from end effector
 */
function emitParticle(x, y) {
    particles.push({
        x: x + (Math.random() - 0.5) * 10,
        y: y + (Math.random() - 0.5) * 10,
        vx: (Math.random() - 0.5) * 2,
        vy: (Math.random() - 0.5) * 2,
        life: 1.0,
        size: Math.random() * 4 + 2
    });
}

/**
 * Update and draw particles
 */
function updateAndDrawParticles() {
    particles = particles.filter(p => p.life > 0);

    particles.forEach(p => {
        p.x += p.vx;
        p.y += p.vy;
        p.life -= 0.02;
        p.size *= 0.98;

        ctx.fillStyle = `rgba(255, 100, 100, ${p.life * 0.8})`;
        ctx.beginPath();
        ctx.arc(p.x, p.y, p.size, 0, 2 * Math.PI);
        ctx.fill();
    });
}

/**
 * Draw animated target with pulse effect
 */
function drawAnimatedTarget(offsetX, offsetY, targetX, targetY, scale) {
    const targetCanvasX = offsetX + targetX * scale;
    const targetCanvasY = offsetY - targetY * scale;

    const time = Date.now() / 1000;
    targetPulsePhase += 0.05;

    // Outer pulse rings
    for (let i = 0; i < 3; i++) {
        const pulseOffset = (targetPulsePhase + i * 2) % 6;
        const pulseAlpha = Math.max(0, 1 - pulseOffset / 4) * 0.3;
        const pulseSize = 15 + pulseOffset * 5;

        ctx.strokeStyle = `rgba(0, 255, 100, ${pulseAlpha})`;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(targetCanvasX, targetCanvasY, pulseSize, 0, 2 * Math.PI);
        ctx.stroke();
    }

    // Main target glow
    ctx.shadowColor = '#00ff64';
    ctx.shadowBlur = 25;

    // Crosshair
    const crossSize = 12 + Math.sin(time * 8) * 2;
    ctx.strokeStyle = '#00ff64';
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(targetCanvasX - crossSize, targetCanvasY);
    ctx.lineTo(targetCanvasX + crossSize, targetCanvasY);
    ctx.moveTo(targetCanvasX, targetCanvasY - crossSize);
    ctx.lineTo(targetCanvasX, targetCanvasY + crossSize);
    ctx.stroke();

    // Center dot
    ctx.fillStyle = '#00ff64';
    ctx.beginPath();
    ctx.arc(targetCanvasX, targetCanvasY, 4, 0, 2 * Math.PI);
    ctx.fill();

    // Fill area
    ctx.fillStyle = 'rgba(0, 255, 100, 0.15)';
    ctx.beginPath();
    ctx.arc(targetCanvasX, targetCanvasY, 20, 0, 2 * Math.PI);
    ctx.fill();

    ctx.shadowBlur = 0;
}

/**
 * Draw labels
 */
function drawLabels(joint1X, joint1Y, offsetX, offsetY, targetX, targetY, scale) {
    ctx.fillStyle = '#e0e0e0';
    ctx.font = 'bold 14px "Segoe UI", sans-serif';
    ctx.shadowColor = 'rgba(0, 0, 0, 0.8)';
    ctx.shadowBlur = 4;

    // Base label
    ctx.fillText('Base', joint1X - 20, joint1Y + 30);

    // Target label
    const targetCanvasX = offsetX + targetX * scale;
    const targetCanvasY = offsetY - targetY * scale;
    ctx.fillText('Target', targetCanvasX + 25, targetCanvasY - 5);

    // Coordinates display
    ctx.font = '12px "Segoe UI", sans-serif';
    ctx.fillStyle = '#00d4ff';
    ctx.fillText(`X: ${targetX.toFixed(2)}m`, 15, canvas.height - 35);
    ctx.fillText(`Y: ${targetY.toFixed(2)}m`, 15, canvas.height - 15);

    ctx.shadowBlur = 0;
}

// ============================================
// SIMULATION LOOP
// ============================================

/**
 * Main simulation step
 */
function simulationStep() {
    // Calculate target joint angles from desired end-effector position
    const ik = inverseKinematics(targetX, targetY);
    const targetTheta1 = ik.theta1;
    const targetTheta2 = ik.theta2;

    // Control Joint 1
    const error1 = targetTheta1 - state1[0];
    const pid1Result = pidController(error1, prevError1, integral1, DT, pid1.kp, pid1.ki, pid1.kd);
    state1 = rk4Step(state1, pid1Result.output, DT);
    integral1 = pid1Result.integral;
    prevError1 = error1;

    // Control Joint 2
    const error2 = targetTheta2 - state2[0];
    const pid2Result = pidController(error2, prevError2, integral2, DT, pid2.kp, pid2.ki, pid2.kd);
    state2 = rk4Step(state2, pid2Result.output, DT);
    integral2 = pid2Result.integral;
    prevError2 = error2;

    // Update time
    simulationTime += DT;

    // Update history
    timeHistory.push(simulationTime);
    angle1History.push(state1[0]);
    angle2History.push(state2[0]);
    error1History.push(error1);
    error2History.push(error2);
    target1History.push(targetTheta1);
    target2History.push(targetTheta2);

    // Limit history size
    if (timeHistory.length > HISTORY_SIZE) {
        timeHistory.shift();
        angle1History.shift();
        angle2History.shift();
        error1History.shift();
        error2History.shift();
        target1History.shift();
        target2History.shift();
    }
}

/**
 * Animation loop
 */
function animate() {
    // Run multiple simulation steps per frame for faster simulation
    for (let i = 0; i < 5; i++) {
        simulationStep();
    }

    // Draw robot
    drawRobot(state1[0], state2[0], targetX, targetY);

    // Update plots every few frames
    if (Math.floor(simulationTime * 10) % 5 === 0) {
        updateTimePlots();
    }

    animationId = requestAnimationFrame(animate);
}

// ============================================
// UI UPDATE FUNCTIONS
// ============================================

/**
 * Update stability indicators
 */
function updateStabilityIndicators() {
    const margins1 = computeMargins(pid1.kp, pid1.ki, pid1.kd);
    const margins2 = computeMargins(pid2.kp, pid2.ki, pid2.kd);

    const stability1 = document.getElementById('stability1');
    const stability2 = document.getElementById('stability2');

    if (margins1.isStable) {
        stability1.innerHTML = 'Stability: <span class="stable">Stable</span>';
        stability1.classList.remove('unstable-indicator');
    } else {
        stability1.innerHTML = 'Stability: <span class="unstable">Unstable</span>';
        stability1.classList.add('unstable-indicator');
    }

    if (margins2.isStable) {
        stability2.innerHTML = 'Stability: <span class="stable">Stable</span>';
        stability2.classList.remove('unstable-indicator');
    } else {
        stability2.innerHTML = 'Stability: <span class="unstable">Unstable</span>';
        stability2.classList.add('unstable-indicator');
    }

    // Update margin displays
    document.getElementById('gm1').textContent = margins1.gainMargin;
    document.getElementById('pm1').textContent = margins1.phaseMargin;
}

/**
 * Reset the simulation
 */
function resetSimulation() {
    // Reset state
    state1 = [0, 0];
    state2 = [0, 0];
    integral1 = 0;
    integral2 = 0;
    prevError1 = 0;
    prevError2 = 0;
    simulationTime = 0;

    // Clear history
    timeHistory = [];
    angle1History = [];
    angle2History = [];
    error1History = [];
    error2History = [];
    target1History = [];
    target2History = [];
}

// ============================================
// HAND TRACKING
// ============================================

/**
 * Initialize hand tracking with MediaPipe
 */
function initHandTracking() {
    handVideoElement = document.getElementById('hand-video');
    handCanvasElement = document.getElementById('hand-canvas');
    handCanvasCtx = handCanvasElement.getContext('2d');

    hands = new Hands({locateFile: (file) => {
        return `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${file}`;
    }});

    hands.setOptions({
        maxNumHands: 1,
        modelComplexity: 1,
        minDetectionConfidence: 0.5,
        minTrackingConfidence: 0.5
    });

    hands.onResults(onHandResults);
}

/**
 * Process hand tracking results
 */
function onHandResults(results) {
    // Clear canvas
    handCanvasCtx.save();
    handCanvasCtx.clearRect(0, 0, handCanvasElement.width, handCanvasElement.height);

    // Update status
    const statusEl = document.getElementById('hand-status');

    if (results.multiHandLandmarks && results.multiHandLandmarks.length > 0) {
        handDetected = true;
        statusEl.textContent = 'Hand Detected';
        statusEl.classList.add('active');

        const landmarks = results.multiHandLandmarks[0];

        // Draw landmarks
        drawConnectors(handCanvasCtx, landmarks, HAND_CONNECTIONS,
                     {color: '#00d4ff', lineWidth: 2});
        drawLandmarks(handCanvasCtx, landmarks,
                     {color: '#ff4444', lineWidth: 1, radius: 3});

        // Get palm position (using wrist as reference point - landmark 0)
        // or use middle finger mcp (landmark 9) for more stable tracking
        const palmX = landmarks[9].x;  // 0 to 1, left to right
        const palmY = landmarks[9].y;  // 0 to 1, top to bottom

        // Map hand position to target coordinates
        // Hand X: 0-1 (left-right in video) -> Target X: -2 to 2
        // Hand Y: 0-1 (top-bottom in video) -> Target Y: 2 to -2 (inverted)
        // Mirror X because webcam is mirrored
        const newTargetX = (1 - palmX) * 4 - 2;  // Map 0-1 to -2 to 2, mirrored
        const newTargetY = (1 - palmY) * 4 - 2;  // Map 0-1 to -2 to 2, inverted

        // Clamp values
        targetX = Math.max(-2, Math.min(2, newTargetX));
        targetY = Math.max(-2, Math.min(2, newTargetY));

        // Update sliders and displays
        document.getElementById('x-target').value = targetX;
        document.getElementById('y-target').value = targetY;
        document.getElementById('x-val').textContent = targetX.toFixed(1);
        document.getElementById('y-val').textContent = targetY.toFixed(1);

        // Draw target indicator on hand canvas
        const canvasX = (1 - palmX) * handCanvasElement.width;
        const canvasY = palmY * handCanvasElement.height;
        handCanvasCtx.beginPath();
        handCanvasCtx.arc(canvasX, canvasY, 10, 0, 2 * Math.PI);
        handCanvasCtx.strokeStyle = '#00ff64';
        handCanvasCtx.lineWidth = 3;
        handCanvasCtx.stroke();
    } else {
        handDetected = false;
        statusEl.textContent = 'No Hand Detected';
        statusEl.classList.remove('active');
    }

    handCanvasCtx.restore();
}

/**
 * Start hand tracking camera
 */
async function startHandTracking() {
    if (!hands) {
        initHandTracking();
    }

    try {
        camera = new Camera(handVideoElement, {
            onFrame: async () => {
                await hands.send({image: handVideoElement});
            },
            width: 320,
            height: 240
        });

        await camera.start();
        isHandTrackingActive = true;
        document.getElementById('hand-toggle-btn').textContent = 'Disable Hand Control';
        document.getElementById('hand-toggle-btn').style.background = 'linear-gradient(135deg, #ff4444 0%, #cc3333 100%)';
        document.getElementById('hand-status').textContent = 'Camera On';
    } catch (error) {
        console.error('Error starting camera:', error);
        alert('Could not access camera. Please ensure camera permissions are granted.');
    }
}

/**
 * Stop hand tracking camera
 */
async function stopHandTracking() {
    if (camera) {
        await camera.stop();
        camera = null;
    }
    isHandTrackingActive = false;
    handDetected = false;
    document.getElementById('hand-toggle-btn').textContent = 'Enable Hand Control';
    document.getElementById('hand-toggle-btn').style.background = 'linear-gradient(135deg, #00d4ff 0%, #0099cc 100%)';
    document.getElementById('hand-status').textContent = 'Camera Off';
    document.getElementById('hand-status').classList.remove('active');

    // Clear canvas
    handCanvasCtx.clearRect(0, 0, handCanvasElement.width, handCanvasElement.height);
}

/**
 * Toggle hand tracking on/off
 */
function toggleHandTracking() {
    if (isHandTrackingActive) {
        stopHandTracking();
    } else {
        startHandTracking();
    }
}

// ============================================
// EVENT LISTENERS
// ============================================

function setupEventListeners() {
    // Joint 1 sliders
    document.getElementById('kp1').addEventListener('input', (e) => {
        pid1.kp = parseFloat(e.target.value);
        document.getElementById('kp1-val').textContent = pid1.kp.toFixed(1);
        updateBodePlot();
        updateStepPlot();
        updateStabilityIndicators();
    });

    document.getElementById('ki1').addEventListener('input', (e) => {
        pid1.ki = parseFloat(e.target.value);
        document.getElementById('ki1-val').textContent = pid1.ki.toFixed(1);
        updateBodePlot();
        updateStepPlot();
        updateStabilityIndicators();
    });

    document.getElementById('kd1').addEventListener('input', (e) => {
        pid1.kd = parseFloat(e.target.value);
        document.getElementById('kd1-val').textContent = pid1.kd.toFixed(1);
        updateBodePlot();
        updateStepPlot();
        updateStabilityIndicators();
    });

    // Joint 2 sliders
    document.getElementById('kp2').addEventListener('input', (e) => {
        pid2.kp = parseFloat(e.target.value);
        document.getElementById('kp2-val').textContent = pid2.kp.toFixed(1);
        updateStabilityIndicators();
    });

    document.getElementById('ki2').addEventListener('input', (e) => {
        pid2.ki = parseFloat(e.target.value);
        document.getElementById('ki2-val').textContent = pid2.ki.toFixed(1);
        updateStabilityIndicators();
    });

    document.getElementById('kd2').addEventListener('input', (e) => {
        pid2.kd = parseFloat(e.target.value);
        document.getElementById('kd2-val').textContent = pid2.kd.toFixed(1);
        updateStabilityIndicators();
    });

    // Target position sliders
    document.getElementById('x-target').addEventListener('input', (e) => {
        targetX = parseFloat(e.target.value);
        document.getElementById('x-val').textContent = targetX.toFixed(1);
    });

    document.getElementById('y-target').addEventListener('input', (e) => {
        targetY = parseFloat(e.target.value);
        document.getElementById('y-val').textContent = targetY.toFixed(1);
    });

    // Reset button
    document.getElementById('reset-btn').addEventListener('click', resetSimulation);

    // Hand tracking toggle button
    document.getElementById('hand-toggle-btn').addEventListener('click', toggleHandTracking);
}

// ============================================
// INITIALIZATION
// ============================================

function init() {
    initCanvas();
    initHandTracking();
    setupEventListeners();
    updateBodePlot();
    updateStepPlot();
    updateStabilityIndicators();

    // Start animation
    animate();
}

// Start when DOM is ready
document.addEventListener('DOMContentLoaded', init);
