// SPDX-License-Identifier: MIT
pragma solidity ^0.8.19;

/**
 * HealthMonitorV2
 *
 * Adds two real blockchain use-cases on top of batch hashing:
 *
 * 1. DEVICE REGISTRY
 *    - Owner registers authorised ESP32 devices on-chain
 *    - Backend rejects data from unregistered devices
 *    - Prevents spoofed or rogue sensor data
 *
 * 2. CRITICAL ALERT + ACKNOWLEDGMENT SLA
 *    - When ML flags "critical" or "device_error", alert is written
 *      to chain IMMEDIATELY (not batched)
 *    - A clinician must acknowledge the alert on-chain within ACK_WINDOW
 *    - If window expires without ACK, anyone can call escalate()
 *    - Creates tamper-proof audit trail: alert fired at T, ACKed at T+N
 *    - Legally defensible — cannot be altered after the fact
 */
contract HealthMonitorV2 {

    // ── Constants ─────────────────────────────────────────────────────────────
    uint256 public constant ACK_WINDOW = 15 minutes;

    // ── Types ─────────────────────────────────────────────────────────────────
    struct Device {
        bool    registered;
        string  deviceId;
        address registeredBy;
        uint256 registeredAt;
    }

    struct CriticalAlert {
        uint256 id;
        string  deviceId;
        bytes32 dataHash;       // SHA-256 of the raw reading JSON
        string  label;          // "critical" | "device_error"
        uint256 hrScaled;       // HR bpm (integer)
        uint256 tempScaled;     // Temp * 100  (avoid floats, e.g. 3865 = 38.65°C)
        uint256 spo2;           // SpO2 %
        uint256 respRate;       // RespRate breaths/min
        uint256 confidence;     // confidence * 10000 (e.g. 8750 = 87.50%)
        uint256 raisedAt;       // block.timestamp when alert was raised
        bool    acknowledged;
        address acknowledgedBy;
        uint256 acknowledgedAt;
        bool    escalated;
        uint256 escalatedAt;
    }

    struct BatchRecord {
        bytes32 dataHash;
        uint256 timestamp;
        bool    isAlert;
        string  alertType;
    }

    // ── State ─────────────────────────────────────────────────────────────────
    address public owner;

    mapping(bytes32 => Device) private _devices;   // keccak256(deviceId) → Device
    bytes32[]                  private _deviceKeys;

    CriticalAlert[] private _alerts;
    BatchRecord[]   private _batches;

    // ── Events ────────────────────────────────────────────────────────────────
    event DeviceRegistered(string deviceId, address registeredBy, uint256 timestamp);
    event DeviceRevoked   (string deviceId, uint256 timestamp);

    event CriticalAlertRaised(
        uint256 indexed alertId,
        string  deviceId,
        string  label,
        uint256 timestamp
    );
    event AlertAcknowledged(
        uint256 indexed alertId,
        address acknowledgedBy,
        uint256 acknowledgedAt,
        uint256 responseTimeSeconds
    );
    event AlertEscalated(
        uint256 indexed alertId,
        string  deviceId,
        uint256 escalatedAt,
        uint256 overdueBySeconds
    );

    event BatchStored(bytes32 indexed dataHash, uint256 timestamp, bool isAlert);

    // ── Errors ────────────────────────────────────────────────────────────────
    error NotOwner();
    error DeviceNotRegistered(string deviceId);
    error DeviceAlreadyRegistered(string deviceId);
    error AlertNotFound(uint256 alertId);
    error AlreadyAcknowledged(uint256 alertId);
    error AckWindowStillOpen(uint256 alertId, uint256 secondsRemaining);
    error AlreadyEscalated(uint256 alertId);

    // ── Modifiers ─────────────────────────────────────────────────────────────
    modifier onlyOwner() {
        if (msg.sender != owner) revert NotOwner();
        _;
    }

    modifier deviceMustExist(string calldata deviceId) {
        if (!_devices[keccak256(bytes(deviceId))].registered)
            revert DeviceNotRegistered(deviceId);
        _;
    }

    // ── Constructor ───────────────────────────────────────────────────────────
    constructor() {
        owner = msg.sender;
    }

    // ══════════════════════════════════════════════════════════════════════════
    // 1. DEVICE REGISTRY
    // ══════════════════════════════════════════════════════════════════════════

    /**
     * Register an authorised IoT device.
     * Backend should call isDeviceRegistered() before accepting readings.
     */
    function registerDevice(string calldata deviceId) external onlyOwner {
        bytes32 key = keccak256(bytes(deviceId));
        if (_devices[key].registered) revert DeviceAlreadyRegistered(deviceId);

        _devices[key] = Device({
            registered:    true,
            deviceId:      deviceId,
            registeredBy:  msg.sender,
            registeredAt:  block.timestamp,
        });
        _deviceKeys.push(key);

        emit DeviceRegistered(deviceId, msg.sender, block.timestamp);
    }

    function revokeDevice(string calldata deviceId) external onlyOwner {
        bytes32 key = keccak256(bytes(deviceId));
        if (!_devices[key].registered) revert DeviceNotRegistered(deviceId);
        _devices[key].registered = false;
        emit DeviceRevoked(deviceId, block.timestamp);
    }

    function isDeviceRegistered(string calldata deviceId) external view returns (bool) {
        return _devices[keccak256(bytes(deviceId))].registered;
    }

    function getDevice(string calldata deviceId)
        external view
        returns (bool registered, address registeredBy, uint256 registeredAt)
    {
        Device memory d = _devices[keccak256(bytes(deviceId))];
        return (d.registered, d.registeredBy, d.registeredAt);
    }

    // ══════════════════════════════════════════════════════════════════════════
    // 2. CRITICAL ALERT + ACK SLA
    // ══════════════════════════════════════════════════════════════════════════

    /**
     * Raise a critical alert immediately when ML flags a reading.
     * Called by backend for every "critical" or "device_error" prediction.
     * Vitals are stored on-chain so the alert is self-contained and verifiable.
     *
     * @param tempScaled  temperature * 100 (e.g. 39.65°C → 3965)
     * @param confidence  model confidence * 10000 (e.g. 87.5% → 8750)
     */
    function raiseAlert(
        string  calldata deviceId,
        bytes32          dataHash,
        string  calldata label,
        uint256          hr,
        uint256          tempScaled,
        uint256          spo2,
        uint256          respRate,
        uint256          confidence
    )
        external
        onlyOwner
        deviceMustExist(deviceId)
        returns (uint256 alertId)
    {
        alertId = _alerts.length;
        _alerts.push(CriticalAlert({
            id:             alertId,
            deviceId:       deviceId,
            dataHash:       dataHash,
            label:          label,
            hrScaled:       hr,
            tempScaled:     tempScaled,
            spo2:           spo2,
            respRate:       respRate,
            confidence:     confidence,
            raisedAt:       block.timestamp,
            acknowledged:   false,
            acknowledgedBy: address(0),
            acknowledgedAt: 0,
            escalated:      false,
            escalatedAt:    0,
        }));

        emit CriticalAlertRaised(alertId, deviceId, label, block.timestamp);
    }

    /**
     * Clinician acknowledges an alert on-chain.
     * Anyone with wallet access can call this (doctor, nurse, on-call system).
     * Records WHO acknowledged and WHEN — creates accountability.
     */
    function acknowledgeAlert(uint256 alertId) external {
        if (alertId >= _alerts.length)  revert AlertNotFound(alertId);
        CriticalAlert storage alert = _alerts[alertId];
        if (alert.acknowledged)         revert AlreadyAcknowledged(alertId);

        alert.acknowledged   = true;
        alert.acknowledgedBy = msg.sender;
        alert.acknowledgedAt = block.timestamp;

        uint256 responseTime = block.timestamp - alert.raisedAt;
        emit AlertAcknowledged(alertId, msg.sender, block.timestamp, responseTime);
    }

    /**
     * Escalate an alert that has not been acknowledged within ACK_WINDOW.
     * Anyone can call this — no trust required. Emits an on-chain event
     * that monitoring systems (pagers, dashboards) listen to.
     */
    function escalateAlert(uint256 alertId) external {
        if (alertId >= _alerts.length) revert AlertNotFound(alertId);
        CriticalAlert storage alert = _alerts[alertId];

        if (alert.acknowledged)  revert AlreadyAcknowledged(alertId);
        if (alert.escalated)     revert AlreadyEscalated(alertId);

        uint256 deadline = alert.raisedAt + ACK_WINDOW;
        if (block.timestamp < deadline)
            revert AckWindowStillOpen(alertId, deadline - block.timestamp);

        alert.escalated   = true;
        alert.escalatedAt = block.timestamp;

        emit AlertEscalated(
            alertId,
            alert.deviceId,
            block.timestamp,
            block.timestamp - deadline
        );
    }

    // ── Alert reads ───────────────────────────────────────────────────────────
    function alertCount() external view returns (uint256) {
        return _alerts.length;
    }

    function getAlert(uint256 alertId)
        external view
        returns (CriticalAlert memory)
    {
        if (alertId >= _alerts.length) revert AlertNotFound(alertId);
        return _alerts[alertId];
    }

    function getPendingAlerts() external view returns (CriticalAlert[] memory) {
        uint256 count = 0;
        for (uint256 i = 0; i < _alerts.length; i++) {
            if (!_alerts[i].acknowledged && !_alerts[i].escalated) count++;
        }
        CriticalAlert[] memory pending = new CriticalAlert[](count);
        uint256 j = 0;
        for (uint256 i = 0; i < _alerts.length; i++) {
            if (!_alerts[i].acknowledged && !_alerts[i].escalated)
                pending[j++] = _alerts[i];
        }
        return pending;
    }

    // ══════════════════════════════════════════════════════════════════════════
    // 3. BATCH HASH (existing feature, kept for audit trail)
    // ══════════════════════════════════════════════════════════════════════════

    function storeBatchHash(
        bytes32        dataHash,
        bool           isAlert,
        string calldata alertType
    ) external onlyOwner {
        _batches.push(BatchRecord({
            dataHash:  dataHash,
            timestamp: block.timestamp,
            isAlert:   isAlert,
            alertType: alertType,
        }));
        emit BatchStored(dataHash, block.timestamp, isAlert);
    }

    function batchCount() external view returns (uint256) { return _batches.length; }

    function getBatch(uint256 i)
        external view
        returns (bytes32 dataHash, uint256 timestamp, bool isAlert, string memory alertType)
    {
        require(i < _batches.length, "Index out of bounds");
        BatchRecord memory b = _batches[i];
        return (b.dataHash, b.timestamp, b.isAlert, b.alertType);
    }

    // ── Admin ─────────────────────────────────────────────────────────────────
    function transferOwnership(address newOwner) external onlyOwner {
        require(newOwner != address(0), "Zero address");
        owner = newOwner;
    }
}
