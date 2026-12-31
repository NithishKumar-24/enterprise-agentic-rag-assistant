# Corporate IT Support & Troubleshooting Guide (Demonstration Document)

> **Disclaimer:** This guide contains fictional demonstration IT support procedures created strictly for software testing and portfolio demonstration purposes. It does not describe real corporate infrastructure or credentials.

**Document ID:** IT-SOP-002  
**Version:** 2.0 (Demo)  
**Effective Date:** January 1, 2026  
**Owner:** Enterprise IT Service Desk

---

## 1. VPN Connection Problems

Use the corporate VPN client (**CorpConnect WireGuard / OpenVPN Agent**) whenever accessing internal code repositories, staging servers, payroll portals, or intranet dashboards from outside the office.

**Step-by-step troubleshooting:**
1. Verify your internet connection works by opening a standard external website.
2. Confirm you selected the closest regional gateway (e.g., `vpn-ap-south`, `vpn-eu-west`, or `vpn-us-east`).
3. Disconnect, wait 10 seconds, completely quit the VPN client from the system tray, and relaunch it.
4. Approve the **Multi-Factor Authentication (MFA)** push prompt on your registered authenticator app within 60 seconds.
5. Check system clock synchronization (skew greater than 2 minutes causes certificate validation errors).
6. Flush your local DNS cache:
   - **Windows:** `ipconfig /flushdns`
   - **macOS:** `sudo dscacheutil -flushcache; sudo killall -HUP mDNSResponder`
   - **Linux:** `sudo resolvectl flush-caches`
7. If connecting from a hotel, airport, or restrictive Wi-Fi network, switch the VPN transport protocol in **Settings → Connection → TCP Port 443** or test via a mobile hotspot.

If errors persist with code `ERR-VPN-403` or `TLS Handshake Failed`, submit or reference an IT ticket routed to **Network Operations**.

---

## 2. VPN Password Reset

Corporate VPN access uses your **Single Sign-On (SSO)** password.

1. Open the self-service identity portal: `https://sso-reset.example-company.local` (accessible without VPN).
2. Click **Forgot Password / Reset SSO Credentials**.
3. Verify your identity using your corporate email and registered **MFA device**.
4. Create a new password meeting corporate requirements:
   - Minimum **14 characters**
   - Includes uppercase, lowercase, numbers, and a special character
   - Must not match your last **10 passwords**
5. Wait **2 minutes** for directory synchronization.
6. Sign out of the VPN client, restart the client, and log in with your new SSO password.

**Locked out of MFA?** Contact the IT Service Desk verification line or raise a **HIGH** priority ticket with your manager copied to initiate a temporary MFA reset.

---

## 3. Laptop Troubleshooting

Perform these checks before requesting hardware servicing:

- **Laptop will not power on:** Unplug all USB peripherals and docks. Hold the power button for **15 seconds**, reconnect the original manufacturer charger directly to the laptop (bypassing USB-C hubs), wait 5 minutes, and press power.
- **Slow performance or overheating:** Open Task Manager (Windows) or Activity Monitor (macOS) to check CPU/RAM consumers, ensure at least **15% free disk space**, close idle browser tabs, and restart cleanly.
- **Frozen screen:** Wait 60 seconds; if unresponsive, perform a forced reboot by holding the power button for 10 seconds. Note whether a Blue Screen / Kernel Panic code appeared.
- **Battery draining fast:** Check battery health settings and verify the charger wattage matches your model (65W minimum for ultrabooks, 100W+ for engineering workstations).
- **No display on external monitor:** Test a direct HDMI/USB-C cable to rule out docking station faults, update display drivers, and verify display projection mode (`Win+P` on Windows).

Never attempt to open the laptop chassis or break tamper-evident warranty seals.

---

## 4. Laptop Replacement Procedure

Employees qualify for a laptop replacement under the following conditions:
- **Standard Refresh Cycle:** Laptops are eligible for scheduled replacement every **4 years** (48 months from issue date).
- **Faulty or Damaged Hardware:** Devices with unrepairable motherboard/screen/battery defects certified by **End-User Hardware**, or repeated critical failures (3+ incidents within 90 days).
- **Lost or Stolen Device:** Must be reported immediately (within **1 hour**) to IT Security for remote wipe and device lock.

**Replacement Request Steps:**
1. Run an encrypted backup to **OneDrive / Google Drive / Corporate Cloud Backup** and push any local code commits to Git.
2. Open **IT Portal → Hardware → Request Laptop Replacement**.
3. Attach the existing **Asset Tag** (printed on the underside), reason for replacement, and any diagnostic ticket ID.
4. Obtain **direct manager approval** inside the portal.
5. **End-User Hardware** reviews inventory and approves standard-spec or engineering-spec replacement within **2 business days**.
6. Once dispatched, complete onboarding checklist (SSO login, endpoint encryption check, antivirus status) and return the old laptop within **5 business days** of receiving the new device.

---

## 5. Email Access Issues

- **Repeated password or MFA prompts:** Clear cached credentials in Windows Credential Manager or macOS Keychain, sign out of Outlook/Mail completely, restart, and re-authenticate.
- **Webmail works but desktop client fails:** Reset the mail profile or verify the desktop app is updated to the latest approved version.
- **Missing emails:** Check Junk/Spam, Focused vs Other tabs, and mailbox storage quota (standard quota is **50 GB**).
- **Mobile email setup:** Install the company-managed Mail/Outlook app via the **Mobile Device Management (MDM)** Company Portal; personal unmanaged mail apps are blocked by security policy.

---

## 6. Network Connectivity Problems

- **Corporate Wi-Fi (`CORP-SECURE`):** Requires your SSO certificate. Do not use `CORP-GUEST` for internal resources.
- **No internet despite connected Wi-Fi:** Forget the network, toggle Wi-Fi off for 10 seconds, reconnect, and verify DHCP assigned a valid IP (not `169.254.x.x`).
- **Office Ethernet issues:** Inspect the wall jack port label (e.g., `B3-042`), reseat the patch cable, and include the port label in your IT ticket.
- **Proxy / DNS errors:** Disable third-party browser VPN extensions or personal DNS overrides, as they conflict with corporate split-tunneling rules.

---

## 7. Software Installation Requests

- **Approved Software Catalog:** Standard tools (VS Code, Chrome, Slack, Zoom, Git, Postman, Docker Desktop) can be self-installed via **Company Portal / Managed Software Center** without a ticket.
- **Licensed or Paid Software:** Submit **IT Portal → Software Request** with business justification, tool name, version, and manager approval.
- **Unlisted / Custom Software:** Requires a **Security & License Review** by Desktop Engineering and InfoSec before installation (typically **3–5 business days**).
- Employees must not install pirated software, unlicensed fonts, or unauthorized remote-access tools.

---

## 8. Hardware Support

Support for peripherals (external monitors, USB-C docking stations, keyboards, mice, webcams, headsets, chargers) is managed by **Workplace IT** and **End-User Hardware**.

- Include the device **serial number or asset tag**, desk/conference room location, and observed symptom when raising a ticket.
- Faulty accessories under warranty are swapped directly at the on-site **IT Walk-Up Bar** (Monday–Friday, 10:00 AM – 4:00 PM) or shipped via courier for remote employees within **2–3 business days**.

---

## 9. IT Escalation Procedure

An issue may be escalated when:
- A ticket has exceeded its expected SLA response or resolution target without an update.
- A critical outage prevents an employee from performing work entirely.
- Repeated troubleshooting steps failed to resolve the issue (e.g., unresolved ticket in `In Progress`, `Open`, or `Escalated` state).
- A suspected security incident, lost/stolen device, or phishing compromise occurs.

**Priority Definitions:**
- **CRITICAL:** Complete work stoppage, security breach, lost/stolen device, or multi-user outage.
- **HIGH:** Severe disruption affecting a single user's core duties (e.g., locked out of VPN/SSO, non-booting laptop) with no workaround.
- **MEDIUM:** Partial disruption with a temporary workaround available (e.g., flickering external monitor, intermittent Outlook prompt).
- **LOW:** General questions, cosmetic defects, standard software catalog requests, or non-urgent enhancements.

When creating an escalation, include the original **ticket ID** (if available), concise **issue summary**, and **appropriate priority**.

---

## 10. Expected Support Response Times (SLA)

| Priority | First Response Target | Resolution / Mitigation Target | Support Tier |
| :--- | :--- | :--- | :--- |
| **CRITICAL** | 15 minutes | 4 hours | Tier 2 / On-Call Incident Lead |
| **HIGH** | 1 hour | 1 business day | Tier 2 Specialist |
| **MEDIUM** | 4 business hours | 3 business days | Tier 1 / Tier 2 |
| **LOW** | 1 business day | 5 business days | Tier 1 Service Desk |

Standard IT Service Desk operating hours are **Monday–Friday, 8:00 AM – 8:00 PM IST**, with **24/7 on-call coverage** strictly for **CRITICAL** incidents and lost/stolen devices.
