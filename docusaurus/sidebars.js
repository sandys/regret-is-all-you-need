/** @type {import('@docusaurus/plugin-content-docs').SidebarsConfig} */
module.exports = {
  tutorialSidebar: [
    {
      type: "category",
      label: "W8-RL",
      collapsible: true,
      collapsed: false,
      items: [
        "intro",
        {
          type: "category",
          label: "Getting Started",
          items: [
            "getting-started/prereqs",
            "getting-started/build",
            "getting-started/quickstart",
          ],
        },
        {
          type: "category",
          label: "Guides",
          items: [
            "guides/design2code",
            "guides/swebench",
            "guides/tinker-training",
            "guides/outputs",
          ],
        },
        {
          type: "category",
          label: "Compatibility",
          items: [
            "compatibility/skyrl",
            "compatibility/openenv",
            "compatibility/tinker",
          ],
        },
        {
          type: "category",
          label: "Architecture",
          items: [
            "architecture/overview",
            "architecture/rollout",
            "architecture/emulator-and-rewards",
          ],
        },
        {
          type: "category",
          label: "Rewards",
          items: [
            "rewards/chromiumrl",
            "rewards/design2code",
          ],
        },
        {
          type: "category",
          label: "Operations",
          items: [
            "operations/troubleshooting",
            "operations/avd-caching",
            "operations/ci-and-lints",
          ],
        },
        {
          type: "category",
          label: "Reference",
          items: [
            "reference/cli",
            "reference/envvars",
            "reference/files",
            "reference/glossary",
          ],
        },
      ],
    },
  ],
};
