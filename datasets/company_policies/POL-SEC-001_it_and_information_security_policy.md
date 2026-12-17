# IT and Information Security Policy — Nexora Technologies

> **NOTICE: SYNTHETIC LEARNING DATA — NOT REAL COMPANY POLICIES**  
> This document was created solely as synthetic educational data for the Enterprise AI Company Policy Assistant learning project.

| Metadata Field | Value |
| :--- | :--- |
| **Policy ID** | `POL-SEC-001` |
| **Version** | `v3.0` |
| **Effective Date** | `2026-01-15` |
| **Policy Owner** | Information Security & IT Infrastructure |
| **Applies To** | All Employees, Contractors, and Temporary Staff |

---

## 1. Purpose and Scope

Nexora Technologies protects customer trust, intellectual property, and corporate infrastructure through strict information security controls. This policy establishes mandatory rules for authentication, endpoint security, data classification, network usage, and security incident reporting.

## 2. Authentication and Password Standards

- **Multi-Factor Authentication (MFA):** MFA is **mandatory** for all corporate systems, including SSO, email, VPN, source control (Git), cloud consoles, and HR/finance portals. Hardware security keys or authenticator apps are required; SMS-only MFA is disallowed for privileged accounts.
- **Password Requirements:** Passwords must be at least **14 characters long** and unique per service.
- **Password Manager:** All employees must store corporate credentials inside the company-provisioned **Nexora Vault** password manager.
- **Password Rotation:** Passwords do not expire on an arbitrary 90-day schedule, but must be rotated **immediately** upon suspected compromise or security alert.

## 3. Endpoint and Device Security

- **Company-Issued Hardware:** Corporate data may only be accessed from IT-managed laptops enrolled in Mobile Device Management (MDM).
- **Full-Disk Encryption:** **BitLocker (Windows)** or **FileVault (macOS)** must remain enabled at all times.
- **Screen Lock:** Automatic screen locking must be configured for **5 minutes or less** of inactivity.
- **Removable Media:** USB flash drives and external storage media are **blocked by default**. Temporary exceptions require written approval from IT Security.

## 4. Network Security and Acceptable AI/Cloud Use

- **VPN Usage:** Employees must connect to the **Nexora Corporate VPN** whenever accessing internal engineering, HR, or finance tools from public Wi-Fi or home networks.
- **Data Classification Tiers:**
  1. **Public:** Approved marketing materials and public documentation.
  2. **Internal:** Standard internal communications and general policies.
  3. **Confidential:** Customer contracts, unreleased source code, and financial forecasts.
  4. **Restricted:** PII, payroll records, credentials, and security audit findings.
- **External AI Tools:** **Confidential** and **Restricted** data must **never** be pasted or uploaded into unapproved public generative AI tools, personal cloud storage, or third-party chatbots.

## 5. Security Incident Reporting

- **Reporting Window:** Any suspected phishing attempt, credential leak, malware alert, or lost/stolen laptop must be reported to **`security@nexora-tech.example`** within **1 hour of discovery**.
- **Mandatory Training:** All new hires must complete **Information Security Awareness Training** within **14 calendar days** of their start date (see `POL-HR-004`).

## 6. Cross-References

- Remote work security obligations: **Work From Home Policy (`POL-HR-003`)**.
- Onboarding security setup: **Employee Onboarding Policy (`POL-HR-004`)**.
- Disciplinary measures for violations: **Code of Conduct (`POL-GOV-001`)**.

