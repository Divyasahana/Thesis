// SPDX-License-Identifier: MIT
pragma solidity ^0.8.19;

/**
 * HealthMonitor
 *
 * Stores SHA-256 hashes of IoT data batches and alert events on-chain.
 * Raw sensor data is NOT stored here — only immutable proof hashes.
 *
 * Only the contract owner (backend deployer wallet) can write records.
 */
contract HealthMonitor {

    // ── Types ─────────────────────────────────────────────────────────────────
    struct Record {
        bytes32 dataHash;   // SHA-256 of the canonical JSON batch
        uint256 timestamp;  // block.timestamp (Unix seconds)
        bool    isAlert;    // true when batch contains at least one alert
        string  alertType;  // comma-separated codes: TACHYCARDIA, FEVER, …
    }

    // ── State ─────────────────────────────────────────────────────────────────
    address public owner;
    Record[] private _records;

    // ── Events ────────────────────────────────────────────────────────────────
    event RecordStored(
        bytes32 indexed dataHash,
        uint256         timestamp,
        bool            isAlert,
        string          alertType
    );
    event OwnershipTransferred(address indexed previousOwner, address indexed newOwner);

    // ── Errors ────────────────────────────────────────────────────────────────
    error NotOwner();
    error IndexOutOfBounds(uint256 index, uint256 length);
    error NoRecords();
    error ZeroAddress();

    // ── Modifiers ─────────────────────────────────────────────────────────────
    modifier onlyOwner() {
        if (msg.sender != owner) revert NotOwner();
        _;
    }

    // ── Constructor ───────────────────────────────────────────────────────────
    constructor() {
        owner = msg.sender;
        emit OwnershipTransferred(address(0), msg.sender);
    }

    // ── Write ─────────────────────────────────────────────────────────────────

    /**
     * Store a batch hash on-chain.
     * Called by the backend after accumulating BATCH_SIZE readings.
     *
     * @param dataHash  32-byte SHA-256 digest of the JSON batch
     * @param isAlert   whether the batch contains an alert reading
     * @param alertType comma-separated alert type string (empty if no alert)
     */
    function storeRecord(
        bytes32        dataHash,
        bool           isAlert,
        string calldata alertType
    ) external onlyOwner {
        _records.push(Record({
            dataHash:  dataHash,
            timestamp: block.timestamp,
            isAlert:   isAlert,
            alertType: alertType
        }));

        emit RecordStored(dataHash, block.timestamp, isAlert, alertType);
    }

    // ── Read ──────────────────────────────────────────────────────────────────

    function recordCount() external view returns (uint256) {
        return _records.length;
    }

    function getRecord(uint256 index)
        external view
        returns (
            bytes32 dataHash,
            uint256 timestamp,
            bool    isAlert,
            string memory alertType
        )
    {
        if (index >= _records.length) revert IndexOutOfBounds(index, _records.length);
        Record storage r = _records[index];
        return (r.dataHash, r.timestamp, r.isAlert, r.alertType);
    }

    function latestRecord()
        external view
        returns (
            bytes32 dataHash,
            uint256 timestamp,
            bool    isAlert,
            string memory alertType
        )
    {
        if (_records.length == 0) revert NoRecords();
        return this.getRecord(_records.length - 1);
    }

    // ── Admin ─────────────────────────────────────────────────────────────────

    function transferOwnership(address newOwner) external onlyOwner {
        if (newOwner == address(0)) revert ZeroAddress();
        emit OwnershipTransferred(owner, newOwner);
        owner = newOwner;
    }
}
