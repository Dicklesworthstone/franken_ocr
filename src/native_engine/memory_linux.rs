//! Linux document admission uses the least hard memory limit applying to
//! this process. Containers can see the host's full MemTotal in /proc.

use std::path::{Component, Path, PathBuf};

pub(super) fn effective_memory() -> Option<u64> {
    let host = std::fs::read_to_string("/proc/meminfo").ok().and_then(|s| {
        let kib = s.lines().find_map(|line| line.strip_prefix("MemTotal:"))?;
        kib.trim()
            .strip_suffix(" kB")?
            .trim()
            .parse::<u64>()
            .ok()?
            .checked_mul(1024)
    });
    let limit = std::fs::read_to_string("/proc/self/cgroup")
        .ok()
        .and_then(|groups| {
            let mounts = std::fs::read_to_string("/proc/self/mountinfo").ok()?;
            cgroup_limit(
                &groups,
                &mounts,
                |p| std::fs::read_to_string(p).ok(),
                is_our_group,
            )
        });
    host.into_iter().chain(limit).min()
}

// Distinguish a namespace-relative membership from a bind mount of some
// *other* subtree. Walk cgroup.procs lazily; shared groups can be large.
fn is_our_group(dir: &Path) -> bool {
    use std::io::{BufRead, BufReader};
    let Ok(file) = std::fs::File::open(dir.join("cgroup.procs")) else {
        return false;
    };
    let pid = std::process::id().to_string();
    BufReader::new(file)
        .lines()
        .map_while(Result::ok)
        .any(|line| line == pid)
}

// mountinfo escapes whitespace and backslashes with octal codes, even for a
// valid UTF-8 path. Decode in one pass so a literal "\\040" stays literal.
fn mount_path(field: &str) -> PathBuf {
    use std::os::unix::ffi::OsStringExt;
    let mut rest = field.as_bytes();
    let mut bytes = Vec::with_capacity(rest.len());
    while let Some((&byte, tail)) = rest.split_first() {
        if byte == b'\\'
            && let Some(code) = tail.get(..3)
        {
            let decoded = match code {
                b"040" => Some(b' '),
                b"011" => Some(b'\t'),
                b"012" => Some(b'\n'),
                b"134" => Some(b'\\'),
                _ => None,
            };
            if let Some(c) = decoded {
                bytes.push(c);
                rest = &tail[3..];
                continue;
            }
        }
        bytes.push(byte);
        rest = tail;
    }
    std::ffi::OsString::from_vec(bytes).into()
}

fn cgroup_limit(
    groups: &str,
    mounts: &str,
    read: impl Fn(&Path) -> Option<String>,
    ours: impl Fn(&Path) -> bool,
) -> Option<u64> {
    let mut limit = None;
    for line in mounts.lines() {
        let Some((mount, fs)) = line.split_once(" - ") else {
            continue;
        };
        let mut fs = fs.split_whitespace();
        let kind = fs.next();
        let filename = match kind {
            Some("cgroup2") => "memory.max",
            Some("cgroup")
                if fs
                    .nth(1)
                    .is_some_and(|opts| opts.split(',').any(|c| c == "memory")) =>
            {
                "memory.limit_in_bytes"
            }
            _ => continue,
        };
        let mut fields = mount.split_whitespace().skip(3);
        let (Some(root), Some(point)) = (fields.next(), fields.next()) else {
            continue;
        };
        let point = mount_path(point);
        let root = mount_path(root);
        for entry in groups.lines() {
            let mut entry = entry.splitn(3, ':');
            let (Some(id), Some(controllers), Some(group)) =
                (entry.next(), entry.next(), entry.next())
            else {
                continue;
            };
            let matches = match kind {
                Some("cgroup2") => id == "0" && controllers.is_empty(),
                _ => controllers.split(',').any(|c| c == "memory"),
            };
            let group = Path::new(group);
            if !matches
                || !group.is_absolute()
                || group.components().any(|c| c == Component::ParentDir)
            {
                continue;
            }
            // A cgroup namespace may expose the process group relative to
            // namespace root while mountinfo names a delegated subtree root.
            let leaf = if let Ok(relative) = group.strip_prefix(&root) {
                point.join(relative)
            } else {
                let leaf = point.join(group.strip_prefix("/").expect("absolute group"));
                if !ours(&leaf) {
                    continue;
                }
                leaf
            };
            for dir in leaf.ancestors().take_while(|d| d.starts_with(&point)) {
                if let Some(bytes) =
                    read(&dir.join(filename)).and_then(|s| s.trim().parse::<u64>().ok())
                {
                    limit = Some(limit.map_or(bytes, |old: u64| old.min(bytes)));
                }
            }
        }
    }
    limit
}

#[cfg(test)]
mod tests {
    use super::*;

    fn limit(groups: &str, mounts: &str, files: &[(&str, &str)]) -> Option<u64> {
        cgroup_limit(
            groups,
            mounts,
            |path| {
                files
                    .iter()
                    .find(|(key, _)| Path::new(key) == path)
                    .map(|(_, value)| (*value).to_owned())
            },
            |_| true,
        )
    }

    #[test]
    fn uses_the_effective_hierarchical_limit_in_v1_v2_and_hybrid_cgroups() {
        let mounts = "14 1 0:3 / /v2 rw - cgroup2 cgroup rw\n15 1 0:4 / /v1 rw - cgroup cgroup rw,memory\n16 1 0:5 / /cpu rw - cgroup cgroup rw,cpu,cpuacct";
        let groups = "0::/tenant/job\n2:memory:/v1-job\n3:cpu,cpuacct:/other";
        let files = [
            ("/v2/tenant/job/memory.max", "max"),
            ("/v2/tenant/memory.max", "536870912"),
            ("/v1/v1-job/memory.limit_in_bytes", "1073741824"),
            ("/v1/memory.limit_in_bytes", "9223372036854771712"),
            ("/cpu/other/memory.limit_in_bytes", "15"),
        ];
        assert_eq!(limit(groups, mounts, &files), Some(536870912));
        assert_eq!(limit("2:memory:/v1-job", mounts, &files), Some(1073741824));
    }

    #[test]
    fn delegated_mounts_and_namespaces_resolve_to_the_visible_group() {
        let mounts = r"42 1 0:1 /tenants/blue /cg\040files rw - cgroup2 cgroup2 rw";
        let files = [
            ("/cg files/batch:1/memory.max", "100"),
            ("/cg files/memory.max", "250"),
        ];
        assert_eq!(limit("0::/tenants/blue/batch:1", mounts, &files), Some(100));
        assert_eq!(limit("0::/batch:1", mounts, &files), Some(100));
        assert_eq!(limit("0::/", mounts, &files), Some(250));
    }

    #[test]
    fn bind_mount_of_another_group_cannot_constrain_our_process() {
        let mounts = "42 1 0:1 /other-pod /mnt/other rw - cgroup2 cgroup2 rw";
        assert_eq!(
            cgroup_limit("0::/tenant", mounts, |_| Some("256".into()), |_| false),
            None
        );
    }

    #[test]
    fn unlimited_or_unrelated_groups_do_not_impose_a_limit() {
        let mounts = "15 1 0:4 / /cg rw - cgroup2 cgroup rw";
        let files = [("/cg/memory.max", "max"), ("/memory.max", "12")];
        assert_eq!(limit("0::/job", mounts, &files), None);
        assert_eq!(limit("0::/../../x", mounts, &files), None);
        assert_eq!(limit("2:cpu:/job", mounts, &files), None);
    }
}
