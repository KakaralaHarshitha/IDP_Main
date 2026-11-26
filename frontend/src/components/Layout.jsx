import { useState, useEffect } from "react";
import { NavLink, Link, Outlet, useLocation } from "react-router-dom";
import {
  LayoutDashboard,
  Upload,
  FileCheck2,
  Archive,
  BarChart3,
  MessageSquareText,
  Menu,
  PanelLeftClose,
  PanelLeftOpen,
  ChevronRight,
  FileScan,
} from "lucide-react";
import { getHealth } from "../services/api";

const NAV_ITEMS = [
  {
    category: "WORKSPACE",
    items: [
      { to: "/", label: "Overview", icon: LayoutDashboard, end: true },
      { to: "/upload", label: "Document Intake", icon: Upload },
      { to: "/review", label: "Verification", icon: FileCheck2 },
      { to: "/history", label: "Document Archive", icon: Archive },
    ],
  },
  {
    category: "INTELLIGENCE",
    items: [
      { to: "/evaluation", label: "Model Performance", icon: BarChart3 },
      { to: "/qa", label: "Document Assistant", icon: MessageSquareText },
    ],
  },
];

function getRouteMetadata(pathname) {
  if (pathname === "/") {
    return {
      title: "Document Processing Overview",
      breadcrumbs: ["Dashboard"],
    };
  }
  if (pathname === "/upload") {
    return {
      title: "Document Intake",
      breadcrumbs: ["Dashboard", "Document Intake"],
    };
  }
  if (pathname.startsWith("/review")) {
    const parts = pathname.split("/");
    const id = parts[2];
    return {
      title: "Verification",
      breadcrumbs: id
        ? ["Dashboard", "Verification", `${id.slice(0, 8)}`]
        : ["Dashboard", "Verification"],
    };
  }
  if (pathname === "/history") {
    return {
      title: "Document Archive",
      breadcrumbs: ["Dashboard", "Document Archive"],
    };
  }
  if (pathname === "/evaluation") {
    return {
      title: "Model Performance",
      breadcrumbs: ["Dashboard", "Model Performance"],
    };
  }
  if (pathname === "/qa") {
    return {
      title: "Document Assistant",
      breadcrumbs: ["Dashboard", "Document Assistant"],
    };
  }
  return {
    title: "Intelligent Document Processing",
    breadcrumbs: ["Dashboard"],
  };
}

function Layout() {
  const location = useLocation();
  const routeMeta = getRouteMetadata(location.pathname);

  const [collapsed, setCollapsed] = useState(() => {
    const saved = localStorage.getItem("idp_sidebar_collapsed");
    return saved === "true";
  });
  const [mobileOpen, setMobileOpen] = useState(false);
  const [isMobile, setIsMobile] = useState(false);
  const [apiOnline, setApiOnline] = useState(true);

  useEffect(() => {
    function handleResize() {
      const mobile = window.innerWidth < 768;
      setIsMobile(mobile);
      if (!mobile) {
        setMobileOpen(false);
      }
    }
    handleResize();
    window.addEventListener("resize", handleResize);
    return () => window.removeEventListener("resize", handleResize);
  }, []);

  useEffect(() => {
    localStorage.setItem("idp_sidebar_collapsed", String(collapsed));
  }, [collapsed]);

  useEffect(() => {
    let active = true;
    async function checkApi() {
      try {
        await getHealth();
        if (active) setApiOnline(true);
      } catch {
        if (active) setApiOnline(false);
      }
    }
    checkApi();
    const timer = setInterval(checkApi, 30000);
    return () => {
      active = false;
      clearInterval(timer);
    };
  }, []);

  const toggleSidebar = () => {
    if (isMobile) {
      setMobileOpen((prev) => !prev);
    } else {
      setCollapsed((prev) => !prev);
    }
  };

  const sidebarWidth = isMobile ? "250px" : collapsed ? "68px" : "244px";
  const showLabels = !collapsed || isMobile;

  return (
    <div style={{ display: "flex", minHeight: "100vh", backgroundColor: "#F8F7FB" }}>
      {/* Mobile Backdrop */}
      {isMobile && mobileOpen && (
        <div
          onClick={() => setMobileOpen(false)}
          style={{
            position: "fixed",
            inset: 0,
            backgroundColor: "rgba(48, 40, 58, 0.3)",
            zIndex: 40,
          }}
        />
      )}

      {/* Light Lavender Vertical Sidebar */}
      <aside
        style={{
          width: sidebarWidth,
          minWidth: sidebarWidth,
          backgroundColor: "#D8CBE6",
          color: "#40334F",
          display: "flex",
          flexDirection: "column",
          position: isMobile ? "fixed" : "sticky",
          top: 0,
          left: 0,
          bottom: 0,
          height: "100vh",
          zIndex: 50,
          transform: isMobile && !mobileOpen ? "translateX(-100%)" : "none",
          transition: "width 0.2s ease, transform 0.2s ease",
          borderRight: "1px solid #CBB9DC",
          overflowX: "hidden",
          overflowY: "auto",
        }}
      >
        {/* Project Logo & Name */}
        <div
          style={{
            minHeight: "64px",
            padding: showLabels ? "12px 16px" : "12px",
            display: "flex",
            alignItems: "center",
            justifyContent: showLabels ? "flex-start" : "center",
            borderBottom: "1px solid #CBB9DC",
            flexShrink: 0,
          }}
        >
          <Link
            to="/"
            onClick={() => setMobileOpen(false)}
            style={{
              display: "flex",
              alignItems: "center",
              gap: "10px",
              textDecoration: "none",
              color: "#40334F",
            }}
          >
            <div
              style={{
                width: "32px",
                height: "32px",
                borderRadius: "8px",
                backgroundColor: "#EEE7F5",
                border: "1px solid #C6B2D9",
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
                flexShrink: 0,
              }}
            >
              <FileScan size={17} color="#625174" strokeWidth={2} />
            </div>
            {showLabels && (
              <span
                style={{
                  fontSize: "13px",
                  fontWeight: "600",
                  color: "#40334F",
                  lineHeight: 1.25,
                  letterSpacing: "-0.01em",
                }}
              >
                Intelligent Document Processing
              </span>
            )}
          </Link>
        </div>

        {/* Navigation Groups */}
        <nav style={{ padding: "16px 10px", flex: 1, display: "flex", flexDirection: "column", gap: "18px" }}>
          {NAV_ITEMS.map((group) => (
            <div key={group.category}>
              {showLabels && (
                <div
                  style={{
                    fontSize: "10.5px",
                    fontWeight: "600",
                    letterSpacing: "0.08em",
                    color: "#625174",
                    padding: "0 10px",
                    marginBottom: "6px",
                    textTransform: "uppercase",
                  }}
                >
                  {group.category}
                </div>
              )}
              <div style={{ display: "flex", flexDirection: "column", gap: "3px" }}>
                {group.items.map((item) => {
                  const Icon = item.icon;
                  return (
                    <NavLink
                      key={item.to}
                      to={item.to}
                      end={item.end}
                      onClick={() => setMobileOpen(false)}
                      title={!showLabels ? item.label : undefined}
                      style={({ isActive }) => ({
                        display: "flex",
                        alignItems: "center",
                        gap: "10px",
                        padding: showLabels ? "9px 11px" : "9px 0",
                        justifyContent: showLabels ? "flex-start" : "center",
                        borderRadius: "7px",
                        textDecoration: "none",
                        color: "#40334F",
                        backgroundColor: isActive ? "#EEE7F5" : "transparent",
                        fontWeight: isActive ? "600" : "500",
                        fontSize: "13.5px",
                      })}
                      onMouseEnter={(e) => {
                        if (e.currentTarget.getAttribute("aria-current") !== "page") {
                          e.currentTarget.style.backgroundColor = "#CBB9DC";
                          e.currentTarget.style.color = "#40334F";
                        }
                      }}
                      onMouseLeave={(e) => {
                        if (e.currentTarget.getAttribute("aria-current") !== "page") {
                          e.currentTarget.style.backgroundColor = "transparent";
                          e.currentTarget.style.color = "#40334F";
                        }
                      }}
                    >
                      <Icon size={17} strokeWidth={2} color="#625174" />
                      {showLabels && <span style={{ whiteSpace: "nowrap" }}>{item.label}</span>}
                    </NavLink>
                  );
                })}
              </div>
            </div>
          ))}
        </nav>

        {/* Backend Connection Status & Collapse Option */}
        <div
          style={{
            padding: "12px 10px",
            borderTop: "1px solid #CBB9DC",
            display: "flex",
            flexDirection: "column",
            gap: "10px",
          }}
        >
          {showLabels ? (
            <div
              style={{
                padding: "8px 10px",
                borderRadius: "7px",
                backgroundColor: "#EEE7F5",
                border: "1px solid #C6B2D9",
              }}
            >
              <div style={{ display: "flex", alignItems: "center", gap: "6px", fontSize: "11.5px", fontWeight: "600", color: "#40334F" }}>
                <span
                  style={{
                    width: "7px",
                    height: "7px",
                    borderRadius: "50%",
                    backgroundColor: apiOnline ? "#2E6F56" : "#B43C4E",
                    display: "inline-block",
                  }}
                />
                {apiOnline ? "Backend Connected" : "Backend Offline"}
              </div>
              <div style={{ fontSize: "11px", color: "#625174", marginTop: "2px", fontFamily: "var(--font-mono)" }}>
                127.0.0.1:8000
              </div>
            </div>
          ) : (
            <div
              title={apiOnline ? "Backend Connected (127.0.0.1:8000)" : "Backend Offline"}
              style={{ display: "flex", justifyContent: "center", padding: "4px 0" }}
            >
              <span
                style={{
                  width: "8px",
                  height: "8px",
                  borderRadius: "50%",
                  backgroundColor: apiOnline ? "#2E6F56" : "#B43C4E",
                  display: "inline-block",
                }}
              />
            </div>
          )}

          {!isMobile && (
            <button
              type="button"
              onClick={toggleSidebar}
              title={collapsed ? "Expand sidebar" : "Collapse sidebar"}
              style={{
                width: "100%",
                padding: "8px 10px",
                display: "flex",
                alignItems: "center",
                justifyContent: collapsed ? "center" : "space-between",
                backgroundColor: "transparent",
                border: "1px solid #C6B2D9",
                color: "#40334F",
                borderRadius: "7px",
                fontSize: "12px",
                fontWeight: "500",
              }}
              onMouseEnter={(e) => {
                e.currentTarget.style.backgroundColor = "#CBB9DC";
                e.currentTarget.style.color = "#40334F";
              }}
              onMouseLeave={(e) => {
                e.currentTarget.style.backgroundColor = "transparent";
                e.currentTarget.style.color = "#40334F";
              }}
            >
              {!collapsed && <span>Collapse</span>}
              {collapsed ? <PanelLeftOpen size={16} color="#625174" /> : <PanelLeftClose size={16} color="#625174" />}
            </button>
          )}
        </div>
      </aside>

      {/* Main Content Area */}
      <div style={{ flex: 1, minWidth: 0, display: "flex", flexDirection: "column" }}>
        {/* Clean Top Navigation Header */}
        <header
          style={{
            height: "64px",
            backgroundColor: "#FFFFFF",
            borderBottom: "1px solid #EAE5EF",
            position: "sticky",
            top: 0,
            zIndex: 30,
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            padding: isMobile ? "0 14px" : "0 24px",
            boxSizing: "border-box",
          }}
        >
          {/* Left: Mobile Trigger, Breadcrumb & Page Title */}
          <div style={{ display: "flex", alignItems: "center", gap: "12px", minWidth: 0 }}>
            {isMobile && (
              <button
                type="button"
                onClick={toggleSidebar}
                aria-label="Toggle Navigation Menu"
                style={{
                  backgroundColor: "#F8F7FB",
                  border: "1px solid #EAE5EF",
                  borderRadius: "7px",
                  padding: "7px",
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "center",
                  color: "#30283A",
                }}
              >
                <Menu size={18} />
              </button>
            )}

            <div style={{ minWidth: 0 }}>
              <div
                style={{
                  display: "flex",
                  alignItems: "center",
                  gap: "4px",
                  fontSize: "11.5px",
                  color: "#6F6878",
                  lineHeight: 1.2,
                  marginBottom: "2px",
                }}
              >
                {routeMeta.breadcrumbs.map((crumb, idx) => (
                  <span key={idx} style={{ display: "inline-flex", alignItems: "center", gap: "4px" }}>
                    {idx > 0 && <ChevronRight size={12} color="#C6B2D9" />}
                    <span
                      style={{
                        fontWeight: idx === routeMeta.breadcrumbs.length - 1 ? "600" : "400",
                        color: idx === routeMeta.breadcrumbs.length - 1 ? "#806493" : "#6F6878",
                      }}
                    >
                      {crumb}
                    </span>
                  </span>
                ))}
              </div>

              <h1
                style={{
                  fontSize: "16px",
                  fontWeight: "600",
                  color: "#30283A",
                  margin: 0,
                  lineHeight: 1.25,
                  whiteSpace: "nowrap",
                  overflow: "hidden",
                  textOverflow: "ellipsis",
                }}
              >
                {routeMeta.title}
              </h1>
            </div>
          </div>

          {/* Right: Live API Indicator & Team IDP (MK) Profile */}
          <div style={{ display: "flex", alignItems: "center", gap: isMobile ? "10px" : "14px", flexShrink: 0 }}>
            <div
              style={{
                display: "inline-flex",
                alignItems: "center",
                gap: "6px",
                padding: "5px 11px",
                borderRadius: "9999px",
                backgroundColor: apiOnline ? "#EEF7F3" : "#FDF1F3",
                border: `1px solid ${apiOnline ? "#CBE3D7" : "#F4CCD2"}`,
                color: apiOnline ? "#2E6F56" : "#B43C4E",
                fontSize: "12px",
                fontWeight: "600",
              }}
            >
              <span
                style={{
                  width: "7px",
                  height: "7px",
                  borderRadius: "50%",
                  backgroundColor: apiOnline ? "#2E6F56" : "#B43C4E",
                }}
              />
              <span>{apiOnline ? "Live API" : "API Offline"}</span>
            </div>

            <div
              style={{
                display: "flex",
                alignItems: "center",
                gap: "10px",
                paddingLeft: isMobile ? "4px" : "12px",
                borderLeft: isMobile ? "none" : "1px solid #EAE5EF",
              }}
            >
              <div
                style={{
                  width: "34px",
                  height: "34px",
                  borderRadius: "50%",
                  backgroundColor: "#967BAF",
                  color: "#FFFFFF",
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "center",
                  fontWeight: "600",
                  fontSize: "12.5px",
                  letterSpacing: "0.02em",
                }}
              >
                MK
              </div>
              {!isMobile && (
                <div style={{ display: "flex", flexDirection: "column" }}>
                  <span style={{ fontSize: "13px", fontWeight: "600", color: "#30283A", lineHeight: 1.2 }}>
                    Team IDP
                  </span>
                  <span style={{ fontSize: "11px", color: "#6F6878", lineHeight: 1.25 }}>
                    Document Operations
                  </span>
                </div>
              )}
            </div>
          </div>
        </header>

        {/* Page Content */}
        <main
          style={{
            flex: 1,
            padding: isMobile ? "18px 14px" : "24px",
            maxWidth: "1440px",
            width: "100%",
            margin: "0 auto",
            boxSizing: "border-box",
          }}
        >
          <Outlet />
        </main>
      </div>
    </div>
  );
}

export default Layout;
