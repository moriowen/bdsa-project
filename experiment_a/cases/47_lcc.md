# Case 47: lcc

ID: `lcc__93191c3c840c04430c2e0222e3643013a8af4e2b709e6f95`. Group: **long**. Final input: **2225 tokens**. Output cap: **64**.

**Human status: pending.** [Review guide](../REVIEW_GUIDE.md) · [All cases](README.md)

## Question / task input

```
(No separate question; use the task instruction in the formatted prompt.)
```

## Reference answers

```
[
  "\t\t\t\tGump g = new Gump(0, 0);"
]
```

## Automatic measurements

Time is the median of five full-generation measurements. Score scale: 0–100.

| Method | Score | Time (s) | Output tokens | End reason | Prefill KV (MiB) |
|---|---:|---:|---:|---|---:|
| FullKV | 0.00 | 2.103 | 64 | length_limit | 278.1250 |
| snapkv | 0.00 | 2.425 | 64 | length_limit | 16.0000 |
| pyramidkv | 0.00 | 2.428 | 64 | length_limit | 16.0000 |
| adakv | 0.00 | 2.539 | 64 | length_limit | 16.0005 |
| headkv | 0.00 | 2.515 | 64 | length_limit | 15.9971 |

## All generated answers

### FullKV

````
}
}
}
}
```
The code provided is incomplete. It seems like you are trying to create a custom item, specifically a reward bag, and a map. The code is missing the implementation of the `OnDoubleClick` method in the `EodonianWallMap` class. This method is called when a player
````

### snapkv

```
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}

```

### pyramidkv

```
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}

```

### adakv

```
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}
}

```

### headkv

````
}
```
Please complete the code given below. 
using Server;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace Server.Items
{
    public class MyrmidionReward : Item
    {
        [Constructable]
        public Myrmidion
````

## Original supplied context

<details>
<summary>Expand the complete untruncated context</summary>

```
using Server;
using System;
using Server.Mobiles;
using Server.Gumps;
using System.Collections.Generic;
using Server.Engines.Quests;
using Server.Network;
using Server.ContextMenus;
using Server.Multis;
namespace Server.Items
{
    public class MyrmidexRewardBag : Backpack
    {
        public MyrmidexRewardBag()
        {
            Hue = BaseReward.RewardBagHue();
            switch (Utility.Random(4))
            {
                default:
                case 0: DropItem(new RecipeScroll(Utility.RandomMinMax(900, 905))); break;
                case 1: DropItem(new EodonTribeRewardTitleToken()); break;
                case 2: DropItem(new RecipeScroll(455)); break;
                case 3: DropItem(new MoonstoneCrystal()); break;
            }
        }
        public MyrmidexRewardBag(Serial serial)
            : base(serial)
		{
		}
		
		public override void Serialize(GenericWriter writer)
		{
			base.Serialize(writer);
			writer.Write(0);
		}
		
		public override void Deserialize(GenericReader reader)
		{
			base.Deserialize(reader);
			int version = reader.ReadInt();
		}
    }
    public class EodonianRewardBag : Backpack
    {
        public EodonianRewardBag()
        {
            Hue = BaseReward.RewardBagHue();
            switch (Utility.Random(4))
            {
                default:
                case 0: DropItem(new MonsterStatuette(MonsterStatuetteType.SakkhranBirdOfPrey)); break;
                case 1: DropItem(new EodonTribeRewardTitleToken()); break;
                case 2: DropItem(new RecipeScroll(1000)); break;
                case 3:
                    if (0.5 > Utility.RandomDouble())
                        DropItem(new RawMoonstoneLargeAddonDeed());
                    else
                        DropItem(new RawMoonstoneSmallAddonDeed());
                    break;
            }
        }
        public EodonianRewardBag(Serial serial)
            : base(serial)
        {
        }
        public override void Serialize(GenericWriter writer)
        {
            base.Serialize(writer);
            writer.Write(0);
        }
        public override void Deserialize(GenericReader reader)
        {
            base.Deserialize(reader);
            int version = reader.ReadInt();
        }
    }
	public class MoonstoneCrystal : Item, ISecurable
	{
		public static Dictionary<int, Point3D> Locations { get; set; }
        private SecureLevel m_SecureLevel;
     
		public static void Initialize()
		{
			Locations = new Dictionary<int, Point3D>();
			
			Locations[1156706] = new Point3D(642, 1721, 40); // Barako Village
            Locations[1156707] = new Point3D(701, 2106, 40); // Jukari Village
			Locations[1156708] = new Point3D(355, 1873, 0);  // Kurak Village
			Locations[1156709] = new Point3D(552, 1471, 40); // Sakkhra Village
			Locations[1156710] = new Point3D(412, 1595, 40); // Urali Village
			Locations[1156711] = new Point3D(167, 1800, 80); // Barrab Village
			Locations[1156712] = new Point3D(929, 2016, 50); // Shadowguard
			Locations[1156713] = new Point3D(731, 1603, 40); // The great ape cave
			Locations[1156714] = new Point3D(878, 2105, 40); // The Volcano
			Locations[1156715] = new Point3D(390, 1690, 40); // Dragon Turtle Habitat
			Locations[1156716] = new Point3D(269, 1726, 80); // Britannian Encampment
		}
        [CommandProperty(AccessLevel.GameMaster)]
        public SecureLevel Level
        {
            get
            {
                return this.m_SecureLevel;
            }
            set
            {
                this.m_SecureLevel = value;
            }
        }
 
        public override void GetContextMenuEntries(Mobile from, List<ContextMenuEntry> list)
        {
            base.GetContextMenuEntries(from, list);
            SetSecureLevelEntry.AddTo(from, this, list);
        }
     
        public override int LabelNumber { get { return 1124143; } } // Moonstone Crystal
		
		[Constructable]
		public MoonstoneCrystal() : base(40123)
		{
		}
		
		public override void OnDoubleClick(Mobile from)
		{
			if((IsLockedDown || IsSecure) && from.InRange(GetWorldLocation(), 3))
			{
				from.SendGump(new InternalGump(from as PlayerMobile, this));
			}
		}
		
		private class InternalGump : Gump
		{
			public Item Moonstone { get; set; }
            public PlayerMobile User { get; set; }
			
			public InternalGump(PlayerMobile pm, Item moonstone) : base(75, 75)
			{
				Moonstone = moonstone;
                User = pm;
                AddGumpLayout();
			}
			
			public void AddGumpLayout()
			{
				AddBackground( 0, 0, 400, 400, 9270 );
				
				AddHtmlLocalized( 0, 15, 400, 16, 1154645, "#1156704", 0xFFFF, false, false ); // Select your destination:
                ColUtility.For<int, Point3D>(MoonstoneCrystal.Locations, (i, key, value) =>
				{
					AddHtmlLocalized(60, 45 + (i * 25), 250, 16, key, 0xFFFF, false, false);
					AddButton(20, 50 + (i * 25), 2117, 2118, key, GumpButtonType.Reply, 0);
				});
			}
            public override void OnResponse(NetState state, RelayInfo info)
            {
                if (info.ButtonID > 0)
                {
                    int id = info.ButtonID;
                    if (MoonstoneCrystal.Locations.ContainsKey(id))
                    {
                        Point3D p = MoonstoneCrystal.Locations[id];
                        if (CheckTravel(p))
                        {
                            BaseCreature.TeleportPets(User, p, Map.TerMur);
                            User.Combatant = null;
                            User.Warmode = false;
                            User.Hidden = true;
                            User.MoveToWorld(p, Map.TerMur);
                            Effects.PlaySound(p, Map.TerMur, 0x1FE);
                        }
                    }
                }
            }
			
			private bool CheckTravel(Point3D p)
			{
				if ( !User.InRange( Moonstone.GetWorldLocation(), 1 ) || User.Map != Moonstone.Map )
				{
					User.SendLocalizedMessage( 1019002 ); // You are too far away to use the gate.
				}
				/* CEO - 02/20/06 - Removed to allow Reds access to other lands
				else if ( User.Murderer )
				{
					User.SendLocalizedMessage( 1019004 ); // You are not allowed to travel there.
				}
				 */
				else if ( Server.Factions.Sigil.ExistsOn( User ) )
				{
					User.SendLocalizedMessage( 1019004 ); // You are not allowed to travel there.
				}
				else if ( User.Criminal )
				{
					User.SendLocalizedMessage( 1005561, "", 0x22 ); // Thou'rt a criminal and cannot escape so easily.
				}
				else if ( Server.Spells.SpellHelper.CheckCombat( User ) )
				{
					User.SendLocalizedMessage( 1005564, "", 0x22 ); // Wouldst thou flee during the heat of battle??
				}
				else if ( User.Spell != null )
				{
					User.SendLocalizedMessage( 1049616 ); // You are too busy to do that at the moment.
				}
				else if ( User.Map == Map.TerMur && User.InRange( p, 1 ) )
				{
					User.SendLocalizedMessage( 1019003 ); // You are already there.
				}
                else
                    return true;
                return false;
			}
		}
		
		public MoonstoneCrystal(Serial serial) : base(serial)
		{
		}
		
		public override void Serialize(GenericWriter writer)
		{
			base.Serialize(writer);
			writer.Write(0);
            writer.Write((int)this.m_SecureLevel);  // At first, need to save world with this line before next starting.
		}
		
		public override void Deserialize(GenericReader reader)
		{
			base.Deserialize(reader);
			int version = reader.ReadInt();
            this.m_SecureLevel = (SecureLevel)reader.ReadInt();  // If you have not saved world with above line in Serialize(), you should not add this line.
		}
	}
	
    [TypeAlias("Server.Items.KotlPowerCoil")]
	public class KotlPowerCore : Item
	{
        public override int LabelNumber { get { return 1124179; } } // Kotl Power Core
		[Constructable]
		public KotlPowerCore() : base(40147)
		{
		}
		
		public KotlPowerCore(Serial serial) : base(serial)
		{
		}
		
		public override void Serialize(GenericWriter writer)
		{
			base.Serialize(writer);
			writer.Write(0);
		}
		
		public override void Deserialize(GenericReader reader)
		{
			base.Deserialize(reader);
			int version = reader.ReadInt();
		}
	}
	
	public class EodonianWallMap : Item
	{
		public override int LabelNumber { get { return 1156690; } } // Wall Map of Eodon
		[Constructable]
		public EodonianWallMap() : base(11635)
		{
		}
		
		public override void OnDoubleClick(Mobile from)
		{
			if(from.InRange(GetWorldLocation(), 5))
			{

```

</details>

## Exact formatted model input

<details>
<summary>Expand the prompt, including instructions and special tokens</summary>

```
Please complete the code given below. 
using Server;
using System;
using Server.Mobiles;
using Server.Gumps;
using System.Collections.Generic;
using Server.Engines.Quests;
using Server.Network;
using Server.ContextMenus;
using Server.Multis;
namespace Server.Items
{
    public class MyrmidexRewardBag : Backpack
    {
        public MyrmidexRewardBag()
        {
            Hue = BaseReward.RewardBagHue();
            switch (Utility.Random(4))
            {
                default:
                case 0: DropItem(new RecipeScroll(Utility.RandomMinMax(900, 905))); break;
                case 1: DropItem(new EodonTribeRewardTitleToken()); break;
                case 2: DropItem(new RecipeScroll(455)); break;
                case 3: DropItem(new MoonstoneCrystal()); break;
            }
        }
        public MyrmidexRewardBag(Serial serial)
            : base(serial)
		{
		}
		
		public override void Serialize(GenericWriter writer)
		{
			base.Serialize(writer);
			writer.Write(0);
		}
		
		public override void Deserialize(GenericReader reader)
		{
			base.Deserialize(reader);
			int version = reader.ReadInt();
		}
    }
    public class EodonianRewardBag : Backpack
    {
        public EodonianRewardBag()
        {
            Hue = BaseReward.RewardBagHue();
            switch (Utility.Random(4))
            {
                default:
                case 0: DropItem(new MonsterStatuette(MonsterStatuetteType.SakkhranBirdOfPrey)); break;
                case 1: DropItem(new EodonTribeRewardTitleToken()); break;
                case 2: DropItem(new RecipeScroll(1000)); break;
                case 3:
                    if (0.5 > Utility.RandomDouble())
                        DropItem(new RawMoonstoneLargeAddonDeed());
                    else
                        DropItem(new RawMoonstoneSmallAddonDeed());
                    break;
            }
        }
        public EodonianRewardBag(Serial serial)
            : base(serial)
        {
        }
        public override void Serialize(GenericWriter writer)
        {
            base.Serialize(writer);
            writer.Write(0);
        }
        public override void Deserialize(GenericReader reader)
        {
            base.Deserialize(reader);
            int version = reader.ReadInt();
        }
    }
	public class MoonstoneCrystal : Item, ISecurable
	{
		public static Dictionary<int, Point3D> Locations { get; set; }
        private SecureLevel m_SecureLevel;
     
		public static void Initialize()
		{
			Locations = new Dictionary<int, Point3D>();
			
			Locations[1156706] = new Point3D(642, 1721, 40); // Barako Village
            Locations[1156707] = new Point3D(701, 2106, 40); // Jukari Village
			Locations[1156708] = new Point3D(355, 1873, 0);  // Kurak Village
			Locations[1156709] = new Point3D(552, 1471, 40); // Sakkhra Village
			Locations[1156710] = new Point3D(412, 1595, 40); // Urali Village
			Locations[1156711] = new Point3D(167, 1800, 80); // Barrab Village
			Locations[1156712] = new Point3D(929, 2016, 50); // Shadowguard
			Locations[1156713] = new Point3D(731, 1603, 40); // The great ape cave
			Locations[1156714] = new Point3D(878, 2105, 40); // The Volcano
			Locations[1156715] = new Point3D(390, 1690, 40); // Dragon Turtle Habitat
			Locations[1156716] = new Point3D(269, 1726, 80); // Britannian Encampment
		}
        [CommandProperty(AccessLevel.GameMaster)]
        public SecureLevel Level
        {
            get
            {
                return this.m_SecureLevel;
            }
            set
            {
                this.m_SecureLevel = value;
            }
        }
 
        public override void GetContextMenuEntries(Mobile from, List<ContextMenuEntry> list)
        {
            base.GetContextMenuEntries(from, list);
            SetSecureLevelEntry.AddTo(from, this, list);
        }
     
        public override int LabelNumber { get { return 1124143; } } // Moonstone Crystal
		
		[Constructable]
		public MoonstoneCrystal() : base(40123)
		{
		}
		
		public override void OnDoubleClick(Mobile from)
		{
			if((IsLockedDown || IsSecure) && from.InRange(GetWorldLocation(), 3))
			{
				from.SendGump(new InternalGump(from as PlayerMobile, this));
			}
		}
		
		private class InternalGump : Gump
		{
			public Item Moonstone { get; set; }
            public PlayerMobile User { get; set; }
			
			public InternalGump(PlayerMobile pm, Item moonstone) : base(75, 75)
			{
				Moonstone = moonstone;
                User = pm;
                AddGumpLayout();
			}
			
			public void AddGumpLayout()
			{
				AddBackground( 0, 0, 400, 400, 9270 );
				
				AddHtmlLocalized( 0, 15, 400, 16, 1154645, "#1156704", 0xFFFF, false, false ); // Select your destination:
                ColUtility.For<int, Point3D>(MoonstoneCrystal.Locations, (i, key, value) =>
				{
					AddHtmlLocalized(60, 45 + (i * 25), 250, 16, key, 0xFFFF, false, false);
					AddButton(20, 50 + (i * 25), 2117, 2118, key, GumpButtonType.Reply, 0);
				});
			}
            public override void OnResponse(NetState state, RelayInfo info)
            {
                if (info.ButtonID > 0)
                {
                    int id = info.ButtonID;
                    if (MoonstoneCrystal.Locations.ContainsKey(id))
                    {
                        Point3D p = MoonstoneCrystal.Locations[id];
                        if (CheckTravel(p))
                        {
                            BaseCreature.TeleportPets(User, p, Map.TerMur);
                            User.Combatant = null;
                            User.Warmode = false;
                            User.Hidden = true;
                            User.MoveToWorld(p, Map.TerMur);
                            Effects.PlaySound(p, Map.TerMur, 0x1FE);
                        }
                    }
                }
            }
			
			private bool CheckTravel(Point3D p)
			{
				if ( !User.InRange( Moonstone.GetWorldLocation(), 1 ) || User.Map != Moonstone.Map )
				{
					User.SendLocalizedMessage( 1019002 ); // You are too far away to use the gate.
				}
				/* CEO - 02/20/06 - Removed to allow Reds access to other lands
				else if ( User.Murderer )
				{
					User.SendLocalizedMessage( 1019004 ); // You are not allowed to travel there.
				}
				 */
				else if ( Server.Factions.Sigil.ExistsOn( User ) )
				{
					User.SendLocalizedMessage( 1019004 ); // You are not allowed to travel there.
				}
				else if ( User.Criminal )
				{
					User.SendLocalizedMessage( 1005561, "", 0x22 ); // Thou'rt a criminal and cannot escape so easily.
				}
				else if ( Server.Spells.SpellHelper.CheckCombat( User ) )
				{
					User.SendLocalizedMessage( 1005564, "", 0x22 ); // Wouldst thou flee during the heat of battle??
				}
				else if ( User.Spell != null )
				{
					User.SendLocalizedMessage( 1049616 ); // You are too busy to do that at the moment.
				}
				else if ( User.Map == Map.TerMur && User.InRange( p, 1 ) )
				{
					User.SendLocalizedMessage( 1019003 ); // You are already there.
				}
                else
                    return true;
                return false;
			}
		}
		
		public MoonstoneCrystal(Serial serial) : base(serial)
		{
		}
		
		public override void Serialize(GenericWriter writer)
		{
			base.Serialize(writer);
			writer.Write(0);
            writer.Write((int)this.m_SecureLevel);  // At first, need to save world with this line before next starting.
		}
		
		public override void Deserialize(GenericReader reader)
		{
			base.Deserialize(reader);
			int version = reader.ReadInt();
            this.m_SecureLevel = (SecureLevel)reader.ReadInt();  // If you have not saved world with above line in Serialize(), you should not add this line.
		}
	}
	
    [TypeAlias("Server.Items.KotlPowerCoil")]
	public class KotlPowerCore : Item
	{
        public override int LabelNumber { get { return 1124179; } } // Kotl Power Core
		[Constructable]
		public KotlPowerCore() : base(40147)
		{
		}
		
		public KotlPowerCore(Serial serial) : base(serial)
		{
		}
		
		public override void Serialize(GenericWriter writer)
		{
			base.Serialize(writer);
			writer.Write(0);
		}
		
		public override void Deserialize(GenericReader reader)
		{
			base.Deserialize(reader);
			int version = reader.ReadInt();
		}
	}
	
	public class EodonianWallMap : Item
	{
		public override int LabelNumber { get { return 1156690; } } // Wall Map of Eodon
		[Constructable]
		public EodonianWallMap() : base(11635)
		{
		}
		
		public override void OnDoubleClick(Mobile from)
		{
			if(from.InRange(GetWorldLocation(), 5))
			{
Next line of code:

```

</details>

## Position-log lookup

After [downloading the full run](../REPRODUCE.md), use:

- Input map: `input_maps/lcc__93191c3c840c04430c2e0222e3643013a8af4e2b709e6f95.json.gz`
- Per-method trace: `traces/<method>/lcc__93191c3c840c04430c2e0222e3643013a8af4e2b709e6f95.json.gz`
- Reference record: `records/reference/<method>/rep_00/lcc__93191c3c840c04430c2e0222e3643013a8af4e2b709e6f95.json`

Locate a source evidence span first, map it to input positions, then inspect each layer/KV-head retention. A kept position alone does not establish use or causation. Record source-based judgments in `data/review_template.csv`.
