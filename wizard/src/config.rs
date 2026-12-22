use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

pub const DEFAULT_API_URL: &str = "https://api.grug.ai";

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct Config {
    #[serde(default)]
    pub api_key: String,
    #[serde(default)]
    pub api_url: String,
}

impl Config {
    pub fn is_configured(&self) -> bool {
        !self.api_key.is_empty()
    }

    pub fn effective_url(&self) -> &str {
        if self.api_url.is_empty() {
            DEFAULT_API_URL
        } else {
            &self.api_url
        }
    }
}

/// Validate that a URL uses an http:// or https:// scheme with a non-empty host.
pub fn validate_api_url(url: &str) -> Result<(), String> {
    let trimmed = url.trim();
    let rest = trimmed
        .strip_prefix("https://")
        .or_else(|| trimmed.strip_prefix("http://"))
        .ok_or_else(|| "API URL must start with http:// or https://".to_string())?;
    let host = rest.split('/').next().unwrap_or("");
    if host.is_empty() || host.chars().any(char::is_whitespace) {
        return Err("API URL must contain a valid hostname".to_string());
    }
    Ok(())
}

fn config_path() -> PathBuf {
    let mut p = dirs_home();
    p.push(".config/gryphgen/config.toml");
    p
}

fn dirs_home() -> PathBuf {
    std::env::var("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("/root"))
}

pub fn load() -> Config {
    load_from_path(&config_path())
}

pub fn load_from_path(path: &Path) -> Config {
    let text = match std::fs::read_to_string(path) {
        Ok(t) => t,
        Err(_) => return Config::default(),
    };
    toml::from_str(&text).unwrap_or_default()
}

pub fn save(cfg: &Config) -> Result<(), String> {
    save_to_path(cfg, &config_path())
}

pub fn save_to_path(cfg: &Config, path: &Path) -> Result<(), String> {
    let url = cfg.effective_url();
    validate_api_url(url)?;

    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }

    let to_save = Config {
        api_key: cfg.api_key.clone(),
        api_url: url.to_string(),
    };
    let serialized = toml::to_string_pretty(&to_save).map_err(|e| e.to_string())?;
    std::fs::write(path, serialized).map_err(|e| e.to_string())?;

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))
            .map_err(|e| e.to_string())?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_config_effective_url() {
        let cfg = Config::default();
        assert!(!cfg.is_configured());
        assert_eq!(cfg.effective_url(), DEFAULT_API_URL);
    }

    #[test]
    fn test_validate_api_url() {
        assert!(validate_api_url("https://api.grug.ai").is_ok());
        assert!(validate_api_url("http://127.0.0.1:8090").is_ok());
        assert!(validate_api_url("ftp://example.com").is_err());
        assert!(validate_api_url("file:///etc/passwd").is_err());
        assert!(validate_api_url("https://").is_err());
        assert!(validate_api_url("https://bad host/path").is_err());
    }

    #[test]
    fn test_save_and_load_roundtrip_and_toml_escaping() {
        let dir = std::env::temp_dir().join(format!(
            "gg_wizard_cfg_test_{}",
            std::process::id()
        ));
        let path = dir.join("config.toml");

        let cfg = Config {
            api_key: "grug_key\"with\\quotes\nand_newline".to_string(),
            api_url: "https://api.grug.ai".to_string(),
        };
        save_to_path(&cfg, &path).expect("save should succeed");

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600, "config containing API key must be 0600");
        }

        let loaded = load_from_path(&path);
        assert_eq!(loaded, cfg);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_save_rejects_invalid_url() {
        let dir = std::env::temp_dir().join(format!(
            "gg_wizard_cfg_bad_{}",
            std::process::id()
        ));
        let path = dir.join("config.toml");
        let cfg = Config {
            api_key: "grug_123".to_string(),
            api_url: "javascript:alert(1)".to_string(),
        };
        assert!(save_to_path(&cfg, &path).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
