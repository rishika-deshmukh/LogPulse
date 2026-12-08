"""Plain-English explanations: what a flagged problem's log lines mean, the likely cause and what to check.

Deterministic. A curated knowledge base maps well-known log messages (BGL, OpenStack, OpenSSH, HDFS,
Spark/YARN, generic) to a meaning, a likely cause and a first check. The explanation of a flagged problem is
built from *which messages rose in that period, and by how much vs. normal*, all counted with DuckDB.
Messages we have no entry for are reported honestly as 'not in the knowledge base'.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .correlator import _TROUBLE_SQL
from .storage import connect


@dataclass(frozen=True)
class Known:
    key: str
    pattern: str
    title: str
    meaning: str
    cause: str
    check: str
    category: str  # hardware | software | network | security | capacity | operations | normal


KB: list[Known] = [
    # ---------------------------------------------------------------- BGL / HPC hardware
    Known("bgl_parity", r"parity error|machine check interrupt", "Memory/cache parity error",
          "The CPU detected corrupted data in its cache or memory (a parity check failed) and raised a machine-check.",
          "A failing memory or cache chip on that node, sometimes triggered by heat or ageing hardware.",
          "Look at the node named in the line; if it repeats, take the node out of service and replace the card.", "hardware"),
    Known("bgl_ecc", r"\bddr\b.*(error|correct)|ecc|correctable error|uncorrectable", "Memory (ECC) error",
          "The memory controller found and (if correctable) fixed bit errors in RAM.",
          "Degrading memory module; many correctable errors often come before an uncorrectable crash.",
          "Count errors per node; replace the module if the rate keeps rising.", "hardware"),
    Known("bgl_tlb", r"tlb error|data storage interrupt|instruction cache|data cache|icache|dcache", "CPU cache/TLB error",
          "The processor hit an internal cache or address-translation fault.",
          "Faulty CPU or memory on that node; occasionally a kernel bug.", "Check whether the same node repeats; if so, swap it.", "hardware"),
    Known("bgl_ciod_link", r"ciod:.*(link has been severed|error reading message prefix|failed to read message prefix)",
          "Job lost its I/O connection",
          "The I/O daemon (ciod) that connects a running job to the outside world lost its socket connection.",
          "Usually a symptom: the compute node or its I/O node crashed or was rebooted, so the link dropped.",
          "Find what failed on the same node or rack just before (kernel or hardware errors).", "network"),
    Known("bgl_job_path", r"ciod:.*(invalid or missing program image|chdir.*failed|no such file or directory)",
          "Job started with a wrong path",
          "A job asked to run a program or open a folder that does not exist.",
          "User or job-script error (wrong path or missing file), not a machine fault.",
          "Tell the job owner; filter these out when looking for hardware problems.", "operations"),
    Known("bgl_ciod_other", r"ciod:", "Job I/O daemon error", "The job I/O daemon (ciod) reported a problem talking to a job.",
          "Job crash, bad input paths, or a failing I/O node.", "Check the job and the I/O node it ran on.", "software"),
    Known("bgl_kernel_term", r"rts: kernel terminated|rts panic|kernel panic|generating core|instruction address:|machine state register|core configuration register", "Node kernel crashed",
          "The operating system on a compute node stopped and wrote a crash dump.",
          "A fatal hardware fault or a kernel bug on that node.", "Read the lines just before it on the same node for the trigger.", "software"),
    Known("bgl_nodecard", r"node card is not fully functional|node card.*(fail|not)", "Node card not fully working",
          "The hardware discovery service found a node card (a board of compute nodes) that is not fully functional.",
          "Hardware fault on the board, or the board is being serviced.", "Check service actions and hardware status for that card.", "hardware"),
    Known("bgl_service", r"prepareforservice|service action|end service action", "Planned maintenance",
          "An operator took hardware out of service for a planned service action.",
          "Maintenance, not a fault. Errors around it may be expected side effects.",
          "Confirm with the maintenance schedule before treating it as an incident.", "operations"),
    Known("bgl_lustre", r"lustre|mount.*failed|nfs", "Shared file system problem",
          "A node could not reach or mount the shared file system.", "File-server outage or network problem to storage.",
          "Check the file servers and the storage network.", "network"),
    Known("bgl_temp", r"temperature|over ?temp|fan (speed|fail)|power (supply|module)", "Temperature / power problem",
          "Environmental sensors reported heat, fan or power-supply trouble.", "Cooling or power hardware failing.",
          "Check the rack's cooling and power units.", "hardware"),
    Known("bgl_torus", r"torus|link ?card|receiver.*error|sender.*error", "Interconnect (network) hardware error",
          "The links between compute nodes reported transmission errors.", "Bad cable, link card or connector.",
          "Check the link card and cables named in the line.", "network"),
    Known("bgl_idoproxy", r"idoproxy|mmcs|bglmaster|midplaneswitchcontroller", "Control-system message",
          "The supercomputer's control/management services reported an event.", "Control-system restart or a hardware it manages.",
          "Look at what the control system was doing at that time (boots, restarts).", "operations"),
    # ---------------------------------------------------------------- OpenStack
    Known("os_image_cache", r"image_cache_manager|_run_image_cache_manager_pass", "Image-cache cleanup failed",
          "Nova's periodic job that cleans up cached VM images raised an error (often a stack trace over many lines).",
          "A known nova bug or a missing/locked image file; it usually does not affect running VMs.",
          "Check the image cache directory and nova-compute version.", "software"),
    Known("os_periodic", r"oslo_service\.periodic_task|periodic task", "Background maintenance task error",
          "One of nova's periodic background jobs failed.", "Bug or a resource it needs was unavailable.",
          "Check which task failed in the traceback lines that follow.", "software"),
    Known("os_not_found", r"instance .* could not be found|instancenotfound|http 404|not found", "Resource not found",
          "Something asked for a file, VM or other resource that does not exist (anymore).",
          "It was deleted or moved, a wrong name/path, or a race between delete and another request.", "Usually harmless unless it repeats for live VMs.", "software"),
    Known("os_no_host", r"no valid host", "No server could take the VM",
          "The scheduler found no compute host with enough capacity.", "Cluster out of CPU/RAM/disk, or filters too strict.",
          "Check free capacity on compute hosts.", "capacity"),
    Known("os_spawn_time", r"took [\d.]+ seconds to (spawn|build)", "VM start-up time",
          "Nova reports how long it took to start a VM.", "Slow start-ups come from slow image download, busy host or storage.",
          "Compare with normal start-up times; check the host and image service.", "normal"),
    Known("os_lifecycle", r"lifecycle event", "VM state change",
          "Routine notice that a VM started, stopped, paused or resumed.", "Normal operation.", "Nothing, unless it repeats oddly.", "normal"),
    Known("os_api", r'HTTP/[\d.]+"? status: \d+', "API request",
          "A normal API call was answered (status and response time shown).", "Normal operation.",
          "Only matters if status is 5xx or time is high.", "normal"),
    Known("os_base_file", r"base file|removable base files|active base files|unknown base file", "Image-cache housekeeping",
          "Nova listing or cleaning cached VM image files.", "Normal housekeeping.", "Nothing on its own.", "normal"),
    Known("os_vif", r"virtualinterfacecreate|vif.*(fail|timeout)|neutron", "VM network setup failed",
          "Creating the VM's virtual network interface failed or timed out.", "Networking service (neutron) slow or down.",
          "Check the network service and its agents.", "network"),
    # ---------------------------------------------------------------- SSH / security
    Known("ssh_failed_pw", r"failed password", "Wrong password attempt",
          "Someone tried to log in over SSH with a wrong password.",
          "In large numbers from a few addresses this is an automated password-guessing (brute-force) attack.",
          "Block the top source addresses; disable password login and use SSH keys.", "security"),
    Known("ssh_invalid_user", r"invalid user", "Login for a user that does not exist",
          "A login was attempted for a user name that does not exist on this server.",
          "Attackers trying common user names (admin, test, oracle...).", "Same as brute force: block sources, use fail2ban.", "security"),
    Known("ssh_auth_fail", r"authentication failure", "Authentication failure",
          "The login system (PAM) rejected a login.", "Wrong credentials; in bulk, a password-guessing attack.",
          "Look at the source addresses and user names.", "security"),
    Known("ssh_breakin", r"possible break-in attempt|reverse mapping checking", "Suspicious source address",
          "The address's DNS name did not match its IP, which sshd flags as a possible break-in attempt.",
          "Spoofed or misconfigured attacker infrastructure.", "Treat the source as hostile; block it.", "security"),
    Known("ssh_max_auth", r"maximum authentication attempts|too many authentication failures", "Too many login attempts",
          "A client hit the per-connection limit of login attempts.", "Brute-force tool cycling passwords.", "Block the source.", "security"),
    Known("ssh_disconnect", r"received disconnect|connection closed by|disconnected from|\[preauth\]", "Client disconnected",
          "A client closed the SSH connection, often before logging in.",
          "Normal on its own; in bulk it is the tail end of failed attack attempts.", "Only matters together with failed logins.", "normal"),
    Known("ssh_no_ident", r"did not receive identification string", "Port scan / probe",
          "Something connected to SSH and left without speaking the protocol.", "Port scanners probing the server.",
          "Usually harmless; block if from the same attacking addresses.", "security"),
    Known("ssh_accepted", r"accepted (password|publickey)", "Successful login",
          "A user logged in successfully.", "Normal, unless it comes from an attacking address.",
          "Check successful logins from addresses that also had many failures.", "normal"),
    # ---------------------------------------------------------------- HDFS
    Known("hdfs_recv", r"exception in receiveblock|writeblock .*received exception|packetresponder.*exception",
          "Block write failed", "A data node failed while receiving or forwarding a block of a file.",
          "Data node crash, disk error or network interruption in the write pipeline.", "Check the data node and its disks.", "hardware"),
    Known("hdfs_serving", r"got exception while serving", "Block read failed", "A data node failed while sending a block to a client.",
          "Client disconnect, network problem or missing block.", "Check if the same block/node repeats.", "network"),
    Known("hdfs_missing", r"blockinfo not found|block .* (is not valid|does not exist)|file not found",
          "Missing block", "A block was expected but not found on the data node.", "Block deleted, replica lost or disk failure.",
          "Check replication of the file.", "hardware"),
    # ---------------------------------------------------------------- Spark / YARN
    Known("spark_oom", r"outofmemory|out of memory|java heap space|gc overhead", "Out of memory",
          "A process ran out of memory.", "Too little memory configured, a data skew, or a memory leak.",
          "Increase executor memory or fix the skewed stage.", "capacity"),
    Known("spark_lost_exec", r"lost executor|executorlostfailure|container killed|exit code 143|received signal term",
          "Worker killed or lost", "A Spark executor/container stopped or was killed.",
          "Killed by YARN for using too much memory, pre-emption, or the node died.", "Check YARN logs for the kill reason.", "capacity"),
    Known("spark_fetch", r"fetchfailed|failed to fetch|shuffle", "Shuffle data fetch failed",
          "A task could not fetch data from another executor.", "That executor died or the network dropped.",
          "Find the executor that was lost just before.", "network"),
    # ---------------------------------------------------------------- generic
    Known("gen_timeout", r"timed? ?out|time-out|deadline exceeded", "Timeout",
          "An operation did not finish in the allowed time.", "The other side was slow, overloaded or unreachable.",
          "Check the service being called and the network.", "network"),
    Known("gen_conn", r"connection (refused|reset)|broken pipe|no route to host|network is unreachable",
          "Connection failure", "A network connection was refused or dropped.", "Target service down, restarting or a firewall.",
          "Check that the target service is up and reachable.", "network"),
    Known("gen_disk", r"no space left|disk full|quota exceeded|read-only file system|i/o error", "Disk problem",
          "Writing to disk failed.", "Disk full, failing disk or file system remounted read-only.", "Check free space and disk health.", "capacity"),
    Known("gen_perm", r"permission denied|access denied|unauthori[sz]ed|forbidden", "Permission denied",
          "An action was refused for lack of rights.", "Wrong credentials/config, or someone probing.", "Check who/what was denied.", "security"),
    Known("gen_restart", r"restart(ed|ing)?|reboot(ed|ing)?|shutting down|starting up", "Restart",
          "A service or machine restarted.", "Planned maintenance, a crash, or an automatic recovery.",
          "Check what failed right before the restart.", "operations"),
    Known("gen_crash", r"segfault|segmentation fault|core dumped|fatal|panic|crash", "Crash",
          "A process crashed.", "A bug, bad input, or a hardware fault.", "Read the lines just before the crash.", "software"),
    Known("gen_exception", r"exception|traceback|stack ?trace", "Software exception",
          "A program raised an error (exception).", "A bug or an unexpected condition the code did not handle.",
          "Read the exception type and the first line of the stack trace.", "software"),
    Known("gen_fail", r"\bfail(ed|ure)?\b|unable to|cannot|could not", "Operation failed",
          "Something the system tried to do did not succeed.", "Depends on the operation named in the line.",
          "Read the full message for which operation failed.", "software"),
]
_RX = [(k, re.compile(k.pattern, re.I)) for k in KB]


def match(text: str) -> Known | None:
    for k, rx in _RX:
        if rx.search(text or ""):
            return k
    return None


# --------------------------------------------------------------------------- what rose in a period
def breakdown(ds_dir: str | Path, start: float | None = None, end: float | None = None, entity: str | None = None,
              top: int = 5, trouble_only: bool = True) -> pd.DataFrame:
    """Trouble messages in a period (or for an entity) by template, with their normal rate for comparison."""
    con = connect(ds_dir)
    try:
        span, t0, t1 = con.execute("SELECT max(ts_epoch) - min(ts_epoch), min(ts_epoch), max(ts_epoch) FROM records").fetchone()
        span = span or 1.0
        where, params = ([_TROUBLE_SQL] if trouble_only else ["TRUE"]), []
        if entity:
            where.append("entity_id = ?")
            params.append(entity)
        else:
            where.append("ts_epoch >= ? AND ts_epoch < ?")
            params += [start, end]
        df = con.execute(f"""
            WITH p AS (SELECT template_id, count(*) AS n, min_by(raw, line_no) AS raw, min(line_no) AS line_no,
                              min_by(source_file, line_no) AS source_file, any_value(template) AS template,
                              any_value(service) AS service, any_value(level) AS level
                       FROM records WHERE {' AND '.join(where)} GROUP BY 1 ORDER BY n DESC LIMIT {int(top)})
            SELECT p.*, (SELECT count(*) FROM records r WHERE r.template_id = p.template_id) AS total
            FROM p ORDER BY n DESC""", params).df()
    finally:
        con.close()
    if df.empty:
        return df
    if entity:
        df["normal_in_period"] = None
    else:
        frac = max((end - start), 1.0) / span
        df["normal_in_period"] = (df["total"] - df["n"]).clip(lower=0) * frac  # expected count from the rest of the log
    return df


def _times(n: int, normal: float | None) -> str:
    if normal is None:
        return ""
    if normal < 0.5:
        return "almost never seen at other times"
    r = n / normal
    return f"{r:,.0f}x its normal amount" if r >= 2 else "about its normal amount"


def explain_anomaly(ds_dir: str | Path, a: dict) -> dict:
    """Deterministic explanation of one flagged problem (an Anomaly as dict)."""
    ent = a.get("entity_ids") or []
    if ent:
        df = breakdown(ds_dir, entity=ent[0])
        if df.empty:  # entity flagged for its behaviour (e.g. slow start-up), not for error lines
            df = breakdown(ds_dir, entity=ent[0], trouble_only=False)
    else:
        s = pd.Timestamp(a["window_start"]).timestamp()
        e = pd.Timestamp(a["window_end"]).timestamp()
        df = breakdown(ds_dir, s, e)
    msgs, cats = [], {}
    for r in df.itertuples(index=False):
        k = match(r.template or r.raw)
        msgs.append({
            "message": (r.template or r.raw)[:160], "count": int(r.n), "vs_normal": _times(int(r.n), r.normal_in_period),
            "meaning": k.meaning if k else "Not in LogPulse's knowledge base; read the example line.",
            "title": k.title if k else "Unrecognised message", "category": k.category if k else "unknown",
            "likely_cause": k.cause if k else None, "check": k.check if k else None,
            "example": {"source_file": r.source_file, "line_no": int(r.line_no), "raw": r.raw},
        })
        if k:
            cats[k.key] = cats.get(k.key, 0) + int(r.n)
    # the dominant *recognised* cause drives the headline (weighted by how many lines it covers)
    lead = next((m for m in sorted(msgs, key=lambda m: -m["count"]) if m["likely_cause"] and m["category"] != "normal"), None)
    if lead is None:
        lead = next((m for m in msgs if m["likely_cause"]), None)
    total = int(df["n"].sum()) if not df.empty else 0
    if not msgs:
        headline = "Volume or mix of messages changed, but no error, warning or failure lines were found in this period."
        cause, check = None, "Compare this period with the ones around it on the volume chart."
    elif lead is None:
        headline = f"{total:,} trouble lines, mostly messages LogPulse does not recognise."
        cause, check = None, "Read the example lines below."
    else:
        headline = f"Mainly: {lead['title'].lower()} ({lead['count']:,} lines, {lead['vs_normal']})."
        cause, check = lead["likely_cause"], lead["check"]
    stood_out = [_signal_text(x) for x in a.get("signals", [])][:4]
    if ent and not total_trouble(df, msgs):
        headline = "This item behaved differently from normal ones: " + "; ".join(stood_out) + "."
        cause, check = _entity_cause(a), "Compare this item's lines with a normal one of the same kind."
    where = f"item {ent[0]}" if ent else f"{a['window_start'][:16].replace('T', ' ')} to {a['window_end'][11:16]} UTC"
    return {"anomaly_id": a["anomaly_id"], "where": where, "headline": headline, "stood_out": stood_out, "likely_cause": cause,
            "what_to_check": check, "messages": msgs, "trouble_lines": total,
            "caveat": "Likely cause comes from what these messages usually mean, not from proof for this incident."}


def _signal_text(sig: dict) -> str:
    from .reporter import SIGNAL_WORDS
    name = SIGNAL_WORDS.get(sig["name"], sig["name"].replace("_", " "))
    if sig["name"].startswith(("isolation_forest", "js_")):
        return name
    v, b = sig.get("value"), sig.get("baseline")
    fmt = lambda x: f"{x:,.0f}" if abs(x) >= 100 or float(x).is_integer() else f"{x:,.2f}"
    if b is not None and b > 0 and v is not None:
        r = v / b
        return f"{name}: {fmt(v)} vs normal {fmt(b)}" + (f" ({r:,.1f}x)" if r >= 1.5 else "")
    return f"{name}: {fmt(v)}" + (" (normally none)" if b == 0 else "")


def total_trouble(df: pd.DataFrame, msgs: list[dict]) -> bool:
    return any(m["category"] not in ("normal", "unknown") for m in msgs)


def _entity_cause(a: dict) -> str | None:
    names = {s["name"] for s in a.get("signals", [])}
    if names & {"dur_spawn_s", "dur_build_s"}:
        return "Slow VM creation: typically a busy compute host, slow image download or slow storage."
    if "dur_deallocate_s" in names:
        return "Slow VM deletion: typically storage or network clean-up waiting on another service."
    if names & {"security_count"}:
        return "Many security-related messages from this source: likely automated login attempts."
    return None


EXPLAIN_TASK = (
    "Explain this flagged problem to an engineer who is not a log expert, in 3 to 4 plain sentences: what happened "
    "in this period, why it most likely happened (use only the meanings and likely causes given; do not invent other "
    "causes), and what to check first. Say it is the likely cause, not proven. Copy numbers exactly. No quotation marks."
)


def llm_facts(ex: dict) -> dict:
    return {"where": ex["where"], "summary": ex["headline"], "what_stood_out": ex.get("stood_out", []),
            "likely_cause": ex["likely_cause"], "first_check": ex["what_to_check"],
            "messages": [{k: m[k] for k in ("title", "count", "vs_normal", "meaning", "likely_cause")}
                         for m in ex["messages"][:4]]}


# --------------------------------------------------------------------------- whole-log takeaways
def _lc(t: str) -> str:
    """Lower-case the first letter unless it starts an acronym (VM, CPU, I/O)."""
    return t if len(t) > 1 and (t[1].isupper() or t[1] == "/") else t[:1].lower() + t[1:]


def _pct(a: float, b: float) -> str:
    return f"{100 * a / b:.0f}%" if b else "0%"


def takeaways(ds_dir: str | Path, res=None, graph=None, etype: str | None = None) -> list[str]:
    """3-6 plain-English conclusions an engineer can act on, each backed by a count computed here."""
    con = connect(ds_dir)
    try:
        total, trouble = con.execute(f"SELECT count(*), count(*) FILTER (WHERE {_TROUBLE_SQL}) FROM records").fetchone()
        top = con.execute(f"""SELECT template_id, any_value(template) AS template, min_by(raw, line_no) AS raw, count(*) AS n
                              FROM records WHERE {_TROUBLE_SQL} GROUP BY 1 ORDER BY n DESC LIMIT 12""").df()
        svc = con.execute(f"""SELECT service, count(*) AS n FROM records WHERE {_TROUBLE_SQL} AND service IS NOT NULL
                              GROUP BY 1 ORDER BY n DESC""").df()
        ent = con.execute(f"""SELECT entity_id, any_value(entity_type) AS et, count(*) AS n FROM records WHERE {_TROUBLE_SQL} AND entity_id IS NOT NULL
                              GROUP BY 1 ORDER BY n DESC""").df()
        ssh = con.execute("""SELECT count(*) FILTER (WHERE regexp_matches(message, '(?i)failed password')),
                                    count(*) FILTER (WHERE regexp_matches(message, '(?i)accepted (password|publickey)')),
                                    count(*) FILTER (WHERE regexp_matches(message, '(?i)invalid user'))
                             FROM records""").fetchone()
    finally:
        con.close()
    out: list[str] = []
    if not trouble:
        return [f"No error, warning or failure lines in {total:,} lines: nothing points to a problem."]
    out.append(f"{trouble:,} of {total:,} lines ({_pct(trouble, total)}) report trouble (errors, warnings, failures, "
               "timeouts or security messages).")
    # what the trouble mostly is, grouped by meaning
    groups: dict[str, list] = {}
    for r in top.itertuples(index=False):
        k = match(r.template or r.raw)
        if k and k.category != "normal":
            g = groups.setdefault(k.title, [k, 0])
            g[1] += int(r.n)
    ranked = sorted(groups.values(), key=lambda g: -g[1])[:2]
    for i, (k, n) in enumerate(ranked):
        out.append(f"{'Most common' if i == 0 else 'Second most common'} problem: {k.title.lower()} ({n:,} lines). {k.meaning} Likely cause: {_lc(k.cause)}")
    failed, accepted, invalid = ssh
    if failed + invalid > 1000 and failed > 20 * max(accepted, 1):
        srcs = len(ent)
        lead = ent.iloc[0] if len(ent) else None
        out.append(f"This looks like an automated password-guessing attack: {failed:,} failed-password lines and {invalid:,} "
                   f"lines naming user accounts that do not exist, against {accepted:,} successful logins, from {srcs:,} source addresses"
                   + (f"; the busiest, {lead.entity_id}, alone caused {int(lead.n):,} trouble lines." if lead is not None else "."))
    elif len(ent) >= 5:
        k5 = int(ent["n"].head(5).sum())
        from .reporter import ENTITY_WORDS
        kind = etype or ENTITY_WORDS.get(str(ent["et"].head(5).mode().iloc[0]), "sources")
        if k5 / trouble >= 0.5:
            out.append(f"Trouble is concentrated: the top 5 {kind} produce {_pct(k5, trouble)} of all trouble lines "
                       f"(led by {ent.iloc[0].entity_id}). Look at those first.")
        else:
            out.append(f"Trouble is spread out: {len(ent):,} {kind} report trouble and the top 5 produce only "
                       f"{_pct(k5, trouble)}, which points to a system-wide cause rather than one bad {kind.rstrip('s')}.")
    if len(svc) >= 2:
        out.append(f"{svc.iloc[0].service} produces {_pct(int(svc.iloc[0].n), trouble)} of trouble lines, "
                   f"then {svc.iloc[1].service} ({_pct(int(svc.iloc[1].n), trouble)}).")
    if res is not None:
        w = res.windows
        real = w[w["real_flag"]]
        if len(real):
            day = real["window_start"].dt.strftime("%d %b").value_counts()
            if day.iloc[0] >= 3 and day.iloc[0] / len(real) >= 0.2:
                out.append(f"Problems cluster in time: {int(day.iloc[0])} of {len(real)} flagged periods fall on "
                           f"{day.index[0]}, so start the investigation there.")
    if graph:
        inf = [e for e in graph if e.kind == "inferred"]
        if inf:
            e = inf[0]
            out.append(f"Recurring pattern: trouble in {e.source} is followed by trouble in {e.target} in {e.incidents} "
                       f"incidents (median {e.lag_seconds / 60:.0f} min later), a lead worth checking as cause and effect.")
    return out[:7]
