import React, { useState, useEffect, useCallback } from "react";

// Common symptom options (from backend facts.py)
const SYMPTOM_OPTIONS = [
    "chest pain",
    "shortness of breath",
    "difficulty breathing",
    "dizziness",
    "lightheadedness",
    "nausea",
    "vomiting",
    "fever",
    "cough",
    "headache",
    "confusion",
    "weakness",
    "fatigue",
    "swelling",
    "bleeding",
    "diarrhea",
    "constipation",
];

// Common event options
const EVENT_OPTIONS = [
    "fall",
    "fainting",
    "missed dose",
    "skipped dose",
    "missed medication",
    "refused medication",
    "refused food",
    "refused to eat",
];

// Common dose units
const DOSE_UNITS = ["mg", "mcg", "g", "ml", "tablet", "capsule"];

// Default form state
const getDefaultFormState = () => ({
    pain: {
        present: null, // null = unknown, true = yes, false = no
        severity: null, // 0-10, null if unknown
        locations: [],
    },
    vitals: {
        bp_sys: "",
        bp_dia: "",
        pulse: "",
        spo2: "",
        temp: "",
        temp_unit: "f",
    },
    symptoms: [], // [{name, present}]
    medications: [], // [{name, dose, unit, aliases}]
    events: [], // [{name, occurred}]
});

// Convert form state to facts.json format
function formToJson(form) {
    const result = {
        domain: "healthcare_eldercare",
    };

    // Pain
    result.pain = {
        present: form.pain.present,
        severity_0_10: form.pain.severity,
        location: form.pain.locations.filter((l) => l.trim()),
    };

    // Vitals - only include non-empty values
    const vitals = {};
    if (form.vitals.bp_sys && form.vitals.bp_dia) {
        vitals.blood_pressure = `${form.vitals.bp_sys}/${form.vitals.bp_dia}`;
    }
    if (form.vitals.pulse) {
        vitals.pulse_bpm = Number(form.vitals.pulse);
    }
    if (form.vitals.spo2) {
        vitals.spo2_percent = Number(form.vitals.spo2);
    }
    if (form.vitals.temp) {
        if (form.vitals.temp_unit === "f") {
            vitals.temperature_f = Number(form.vitals.temp);
        } else {
            vitals.temperature_c = Number(form.vitals.temp);
        }
    }
    result.vitals = vitals;

    // Symptoms
    result.symptoms = form.symptoms
        .filter((s) => s.name.trim())
        .map((s) => ({
            name: s.name.trim(),
            present: s.present,
        }));

    // Medications
    result.medications = form.medications
        .filter((m) => m.name.trim())
        .map((m) => ({
            name: m.name.trim(),
            dose: m.dose ? Number(m.dose) : null,
            unit: m.unit || "",
            aliases: [],
        }));

    // Events
    result.events = form.events
        .filter((e) => e.name.trim())
        .map((e) => ({
            name: e.name.trim(),
            occurred: e.occurred,
        }));

    return result;
}

// Try to parse JSON back to form state
function jsonToForm(jsonStr) {
    const form = getDefaultFormState();
    try {
        const obj = JSON.parse(jsonStr);
        if (!obj || typeof obj !== "object") return form;

        // Pain
        if (obj.pain && typeof obj.pain === "object") {
            form.pain.present = obj.pain.present ?? null;
            form.pain.severity = obj.pain.severity_0_10 ?? null;
            const locs = obj.pain.location;
            form.pain.locations = Array.isArray(locs) ? locs : locs ? [locs] : [];
        }

        // Vitals
        if (obj.vitals && typeof obj.vitals === "object") {
            const v = obj.vitals;
            if (v.blood_pressure && typeof v.blood_pressure === "string") {
                const parts = v.blood_pressure.split("/");
                if (parts.length === 2) {
                    form.vitals.bp_sys = parts[0];
                    form.vitals.bp_dia = parts[1];
                }
            }
            if (v.pulse_bpm != null) form.vitals.pulse = String(v.pulse_bpm);
            if (v.spo2_percent != null) form.vitals.spo2 = String(v.spo2_percent);
            if (v.temperature_f != null) {
                form.vitals.temp = String(v.temperature_f);
                form.vitals.temp_unit = "f";
            } else if (v.temperature_c != null) {
                form.vitals.temp = String(v.temperature_c);
                form.vitals.temp_unit = "c";
            }
        }

        // Symptoms
        if (Array.isArray(obj.symptoms)) {
            form.symptoms = obj.symptoms
                .filter((s) => s && (typeof s === "string" || s.name))
                .map((s) => ({
                    name: typeof s === "string" ? s : s.name || "",
                    present: typeof s === "string" ? true : s.present ?? true,
                }));
        }

        // Medications
        if (Array.isArray(obj.medications)) {
            form.medications = obj.medications
                .filter((m) => m && typeof m === "object" && m.name)
                .map((m) => ({
                    name: m.name || "",
                    dose: m.dose != null ? String(m.dose) : "",
                    unit: m.unit || "",
                }));
        }

        // Events
        if (Array.isArray(obj.events)) {
            form.events = obj.events
                .filter((e) => e && (typeof e === "string" || e.name))
                .map((e) => ({
                    name: typeof e === "string" ? e : e.name || "",
                    occurred: typeof e === "string" ? true : e.occurred ?? true,
                }));
        }
    } catch {
        // Invalid JSON, return default
    }
    return form;
}

export default function FactsFormWizard({ value, onChange, disabled }) {
    const [mode, setMode] = useState("form"); // "form" | "json"
    const [form, setForm] = useState(() => jsonToForm(value || ""));
    const [jsonText, setJsonText] = useState(value || "");

    // Sync form → JSON when form changes (in form mode)
    useEffect(() => {
        if (mode === "form") {
            const json = JSON.stringify(formToJson(form), null, 2);
            setJsonText(json);
            onChange?.(json);
        }
    }, [form, mode]);

    // When switching to form mode, parse current JSON
    const switchToForm = useCallback(() => {
        setForm(jsonToForm(jsonText));
        setMode("form");
    }, [jsonText]);

    // When switching to JSON mode, convert form to JSON
    const switchToJson = useCallback(() => {
        const json = JSON.stringify(formToJson(form), null, 2);
        setJsonText(json);
        setMode("json");
    }, [form]);

    // Update JSON text (in JSON mode)
    const handleJsonChange = useCallback(
        (e) => {
            const txt = e.target.value;
            setJsonText(txt);
            onChange?.(txt);
        },
        [onChange]
    );

    // Import JSON passed from parent (e.g., from "Generate from transcript")
    useEffect(() => {
        if (value !== jsonText && value) {
            setJsonText(value);
            if (mode === "form") {
                setForm(jsonToForm(value));
            }
        }
    }, [value]);

    // Pain handlers
    const setPainPresent = (val) => setForm((f) => ({ ...f, pain: { ...f.pain, present: val } }));
    const setPainSeverity = (val) => setForm((f) => ({ ...f, pain: { ...f.pain, severity: val } }));
    const addPainLocation = () =>
        setForm((f) => ({ ...f, pain: { ...f.pain, locations: [...f.pain.locations, ""] } }));
    const updatePainLocation = (idx, val) =>
        setForm((f) => ({
            ...f,
            pain: {
                ...f.pain,
                locations: f.pain.locations.map((l, i) => (i === idx ? val : l)),
            },
        }));
    const removePainLocation = (idx) =>
        setForm((f) => ({
            ...f,
            pain: { ...f.pain, locations: f.pain.locations.filter((_, i) => i !== idx) },
        }));

    // Vitals handlers
    const setVital = (key, val) => setForm((f) => ({ ...f, vitals: { ...f.vitals, [key]: val } }));

    // Symptoms handlers
    const addSymptom = (name = "", present = true) =>
        setForm((f) => ({ ...f, symptoms: [...f.symptoms, { name, present }] }));
    const updateSymptom = (idx, key, val) =>
        setForm((f) => ({
            ...f,
            symptoms: f.symptoms.map((s, i) => (i === idx ? { ...s, [key]: val } : s)),
        }));
    const removeSymptom = (idx) =>
        setForm((f) => ({ ...f, symptoms: f.symptoms.filter((_, i) => i !== idx) }));

    // Medications handlers
    const addMedication = () =>
        setForm((f) => ({ ...f, medications: [...f.medications, { name: "", dose: "", unit: "mg" }] }));
    const updateMedication = (idx, key, val) =>
        setForm((f) => ({
            ...f,
            medications: f.medications.map((m, i) => (i === idx ? { ...m, [key]: val } : m)),
        }));
    const removeMedication = (idx) =>
        setForm((f) => ({ ...f, medications: f.medications.filter((_, i) => i !== idx) }));

    // Events handlers
    const addEvent = (name = "", occurred = true) =>
        setForm((f) => ({ ...f, events: [...f.events, { name, occurred }] }));
    const updateEvent = (idx, key, val) =>
        setForm((f) => ({
            ...f,
            events: f.events.map((e, i) => (i === idx ? { ...e, [key]: val } : e)),
        }));
    const removeEvent = (idx) =>
        setForm((f) => ({ ...f, events: f.events.filter((_, i) => i !== idx) }));

    return (
        <div className="factsFormWizard">
            {/* Mode toggle */}
            <div className="factsModeTabs">
                <button
                    type="button"
                    className={`factsTabBtn ${mode === "form" ? "active" : ""}`}
                    onClick={switchToForm}
                    disabled={disabled}
                >
                    📝 Form Mode
                </button>
                <button
                    type="button"
                    className={`factsTabBtn ${mode === "json" ? "active" : ""}`}
                    onClick={switchToJson}
                    disabled={disabled}
                >
                    {"{ }"} JSON Mode
                </button>
            </div>

            {mode === "json" ? (
                /* JSON Mode */
                <textarea
                    className="textarea mono"
                    rows={10}
                    value={jsonText}
                    onChange={handleJsonChange}
                    disabled={disabled}
                    placeholder='{"domain": "healthcare_eldercare", ...}'
                />
            ) : (
                /* Form Mode */
                <div className="factsFormSections">
                    {/* PAIN SECTION */}
                    <div className="factsSection">
                        <div className="factsSectionTitle">🩹 Pain</div>
                        <div className="factsRow">
                            <label>Pain present?</label>
                            <div className="factsToggleGroup">
                                <button
                                    type="button"
                                    className={`factsToggle ${form.pain.present === true ? "active yes" : ""}`}
                                    onClick={() => setPainPresent(true)}
                                    disabled={disabled}
                                >
                                    ✓ Yes
                                </button>
                                <button
                                    type="button"
                                    className={`factsToggle ${form.pain.present === false ? "active no" : ""}`}
                                    onClick={() => setPainPresent(false)}
                                    disabled={disabled}
                                >
                                    ✗ No
                                </button>
                                <button
                                    type="button"
                                    className={`factsToggle ${form.pain.present === null ? "active unknown" : ""}`}
                                    onClick={() => setPainPresent(null)}
                                    disabled={disabled}
                                >
                                    ? Unknown
                                </button>
                            </div>
                        </div>

                        {form.pain.present === true && (
                            <>
                                <div className="factsRow">
                                    <label>Severity (0-10):</label>
                                    <div className="factsSliderRow">
                                        <input
                                            type="range"
                                            min="0"
                                            max="10"
                                            value={form.pain.severity ?? 0}
                                            onChange={(e) => setPainSeverity(Number(e.target.value))}
                                            disabled={disabled}
                                        />
                                        <span className="factsSliderValue">{form.pain.severity ?? "?"}</span>
                                    </div>
                                </div>

                                <div className="factsRow">
                                    <label>Location:</label>
                                    <div className="factsDynamicList">
                                        {form.pain.locations.map((loc, idx) => (
                                            <div key={idx} className="factsDynamicItem">
                                                <input
                                                    type="text"
                                                    value={loc}
                                                    onChange={(e) => updatePainLocation(idx, e.target.value)}
                                                    placeholder="e.g. lower back, chest..."
                                                    disabled={disabled}
                                                />
                                                <button
                                                    type="button"
                                                    className="factsDynamicRemove"
                                                    onClick={() => removePainLocation(idx)}
                                                    disabled={disabled}
                                                >
                                                    ✕
                                                </button>
                                            </div>
                                        ))}
                                        <button type="button" className="factsAddBtn" onClick={addPainLocation} disabled={disabled}>
                                            + Add location
                                        </button>
                                    </div>
                                </div>
                            </>
                        )}
                    </div>

                    {/* VITALS SECTION */}
                    <div className="factsSection">
                        <div className="factsSectionTitle">❤️ Vitals</div>
                        <div className="factsVitalsGrid">
                            <div className="factsVitalItem">
                                <label>Blood Pressure:</label>
                                <div className="factsBpInput">
                                    <input
                                        type="number"
                                        value={form.vitals.bp_sys}
                                        onChange={(e) => setVital("bp_sys", e.target.value)}
                                        placeholder="120"
                                        disabled={disabled}
                                    />
                                    <span>/</span>
                                    <input
                                        type="number"
                                        value={form.vitals.bp_dia}
                                        onChange={(e) => setVital("bp_dia", e.target.value)}
                                        placeholder="80"
                                        disabled={disabled}
                                    />
                                    <span className="factsUnit">mmHg</span>
                                </div>
                            </div>

                            <div className="factsVitalItem">
                                <label>Pulse:</label>
                                <div className="factsInputWithUnit">
                                    <input
                                        type="number"
                                        value={form.vitals.pulse}
                                        onChange={(e) => setVital("pulse", e.target.value)}
                                        placeholder="72"
                                        disabled={disabled}
                                    />
                                    <span className="factsUnit">BPM</span>
                                </div>
                            </div>

                            <div className="factsVitalItem">
                                <label>SpO2:</label>
                                <div className="factsInputWithUnit">
                                    <input
                                        type="number"
                                        min="50"
                                        max="100"
                                        value={form.vitals.spo2}
                                        onChange={(e) => setVital("spo2", e.target.value)}
                                        placeholder="98"
                                        disabled={disabled}
                                    />
                                    <span className="factsUnit">%</span>
                                </div>
                            </div>

                            <div className="factsVitalItem">
                                <label>Temperature:</label>
                                <div className="factsTempInput">
                                    <input
                                        type="number"
                                        step="0.1"
                                        value={form.vitals.temp}
                                        onChange={(e) => setVital("temp", e.target.value)}
                                        placeholder="98.6"
                                        disabled={disabled}
                                    />
                                    <select
                                        value={form.vitals.temp_unit}
                                        onChange={(e) => setVital("temp_unit", e.target.value)}
                                        disabled={disabled}
                                    >
                                        <option value="f">°F</option>
                                        <option value="c">°C</option>
                                    </select>
                                </div>
                            </div>
                        </div>
                    </div>

                    {/* SYMPTOMS SECTION */}
                    <div className="factsSection">
                        <div className="factsSectionTitle">🤒 Symptoms</div>
                        <div className="factsSymptomPicker">
                            <div className="factsSymptomQuick">
                                {SYMPTOM_OPTIONS.slice(0, 8).map((sym) => (
                                    <button
                                        key={sym}
                                        type="button"
                                        className={`factsQuickBtn ${form.symptoms.some((s) => s.name === sym) ? "selected" : ""}`}
                                        onClick={() => {
                                            if (form.symptoms.some((s) => s.name === sym)) {
                                                setForm((f) => ({ ...f, symptoms: f.symptoms.filter((s) => s.name !== sym) }));
                                            } else {
                                                addSymptom(sym, true);
                                            }
                                        }}
                                        disabled={disabled}
                                    >
                                        {sym}
                                    </button>
                                ))}
                            </div>
                            <select
                                className="factsSymptomSelect"
                                value=""
                                onChange={(e) => {
                                    if (e.target.value && !form.symptoms.some((s) => s.name === e.target.value)) {
                                        addSymptom(e.target.value, true);
                                    }
                                }}
                                disabled={disabled}
                            >
                                <option value="">+ Add symptom...</option>
                                {SYMPTOM_OPTIONS.filter((s) => !form.symptoms.some((fs) => fs.name === s)).map((s) => (
                                    <option key={s} value={s}>
                                        {s}
                                    </option>
                                ))}
                                <option value="__custom__">Other (custom)...</option>
                            </select>
                        </div>

                        {form.symptoms.length > 0 && (
                            <div className="factsSymptomList">
                                {form.symptoms.map((sym, idx) => (
                                    <div key={idx} className="factsSymptomItem">
                                        <input
                                            type="text"
                                            value={sym.name}
                                            onChange={(e) => updateSymptom(idx, "name", e.target.value)}
                                            placeholder="Symptom name"
                                            disabled={disabled}
                                        />
                                        <div className="factsToggleSmall">
                                            <button
                                                type="button"
                                                className={sym.present ? "active yes" : ""}
                                                onClick={() => updateSymptom(idx, "present", true)}
                                                disabled={disabled}
                                            >
                                                Yes
                                            </button>
                                            <button
                                                type="button"
                                                className={!sym.present ? "active no" : ""}
                                                onClick={() => updateSymptom(idx, "present", false)}
                                                disabled={disabled}
                                            >
                                                No
                                            </button>
                                        </div>
                                        <button
                                            type="button"
                                            className="factsDynamicRemove"
                                            onClick={() => removeSymptom(idx)}
                                            disabled={disabled}
                                        >
                                            ✕
                                        </button>
                                    </div>
                                ))}
                            </div>
                        )}
                    </div>

                    {/* MEDICATIONS SECTION */}
                    <div className="factsSection">
                        <div className="factsSectionTitle">💊 Medications</div>
                        <div className="factsMedList">
                            {form.medications.map((med, idx) => (
                                <div key={idx} className="factsMedItem">
                                    <input
                                        type="text"
                                        value={med.name}
                                        onChange={(e) => updateMedication(idx, "name", e.target.value)}
                                        placeholder="Medication name (e.g. ibuprofen)"
                                        disabled={disabled}
                                        className="factsMedName"
                                    />
                                    <input
                                        type="number"
                                        value={med.dose}
                                        onChange={(e) => updateMedication(idx, "dose", e.target.value)}
                                        placeholder="Dose"
                                        disabled={disabled}
                                        className="factsMedDose"
                                    />
                                    <select
                                        value={med.unit}
                                        onChange={(e) => updateMedication(idx, "unit", e.target.value)}
                                        disabled={disabled}
                                    >
                                        {DOSE_UNITS.map((u) => (
                                            <option key={u} value={u}>
                                                {u}
                                            </option>
                                        ))}
                                    </select>
                                    <button
                                        type="button"
                                        className="factsDynamicRemove"
                                        onClick={() => removeMedication(idx)}
                                        disabled={disabled}
                                    >
                                        ✕
                                    </button>
                                </div>
                            ))}
                            <button type="button" className="factsAddBtn" onClick={addMedication} disabled={disabled}>
                                + Add medication
                            </button>
                        </div>
                    </div>

                    {/* EVENTS SECTION */}
                    <div className="factsSection">
                        <div className="factsSectionTitle">⚡ Events</div>
                        <div className="factsEventPicker">
                            <select
                                value=""
                                onChange={(e) => {
                                    if (e.target.value && !form.events.some((ev) => ev.name === e.target.value)) {
                                        addEvent(e.target.value, true);
                                    }
                                }}
                                disabled={disabled}
                            >
                                <option value="">+ Add event...</option>
                                {EVENT_OPTIONS.filter((ev) => !form.events.some((fe) => fe.name === ev)).map((ev) => (
                                    <option key={ev} value={ev}>
                                        {ev}
                                    </option>
                                ))}
                                <option value="__custom__">Other (custom)...</option>
                            </select>
                        </div>

                        {form.events.length > 0 && (
                            <div className="factsEventList">
                                {form.events.map((ev, idx) => (
                                    <div key={idx} className="factsEventItem">
                                        <input
                                            type="text"
                                            value={ev.name}
                                            onChange={(e) => updateEvent(idx, "name", e.target.value)}
                                            placeholder="Event name"
                                            disabled={disabled}
                                        />
                                        <div className="factsToggleSmall">
                                            <button
                                                type="button"
                                                className={ev.occurred ? "active yes" : ""}
                                                onClick={() => updateEvent(idx, "occurred", true)}
                                                disabled={disabled}
                                            >
                                                Occurred
                                            </button>
                                            <button
                                                type="button"
                                                className={!ev.occurred ? "active no" : ""}
                                                onClick={() => updateEvent(idx, "occurred", false)}
                                                disabled={disabled}
                                            >
                                                No
                                            </button>
                                        </div>
                                        <button
                                            type="button"
                                            className="factsDynamicRemove"
                                            onClick={() => removeEvent(idx)}
                                            disabled={disabled}
                                        >
                                            ✕
                                        </button>
                                    </div>
                                ))}
                            </div>
                        )}
                    </div>
                </div>
            )}
        </div>
    );
}
